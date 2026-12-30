//! The Train tab ([`TrainTab`]): the family / size grid ([`family_rows`]) with its licence notices
//! and latency legend, the dataset list ([`dataset_rows`]) and the choices and defaults of the
//! form's fields.

use super::super::EXTRA_SETS;
use super::env::{GpuChoice, env_view};
use super::{TrainPage, one_separator};
use crate::resources::catalog::{self, Platform};
use crate::resources::export::train::TrainPaths;
use crate::server::AppState;
use crate::training::capability::Capability;
use crate::training::dataset::{Balance, BalanceAxis, SceneFilter};
use crate::training::{estimate, recipe};
use askama::Template;

pub(super) struct SizeCell {
    pub(super) label: String,
    pub(super) size: &'static str,
    pub(super) fits: bool,
    /// The full estimate (the cell's tooltip).
    pub(super) estimate: String,
    /// The compact one shown in the cell (`5.4 GB · batch 32 · 20 s`).
    pub(super) short: String,
    /// `light` | `medium` | `heavy` (the legend explains them).
    pub(super) weight: &'static str,
    pub(super) latency: &'static str,
    pub(super) why: String,
}

pub(super) struct FamilyRow {
    pub(super) title: &'static str,
    pub(super) license: &'static str,
    pub(super) available: bool,
    pub(super) why: String,
    pub(super) sizes: Vec<SizeCell>,
    /// Empty cells after the sizes, so every row of the grid has as many cells.
    pub(super) pad: usize,
    /// The family's starting point (`100 ep · patience 15 · lr 1e-4`, [`recipe::recommended`],
    /// [`recipe::default_lr_label`]): what blank Epochs / Patience / Learning rate fields mean.
    pub(super) recommended: String,
    /// The family's default learning rate (`data-default-lr` of its size checkboxes: the page's
    /// Learning rate placeholder follows the ticked family).
    pub(super) default_lr: &'static str,
}

/// One option of the LR schedule select (`""` = the family's default).
pub(super) struct LrScheduleChoice {
    pub(super) value: &'static str,
    pub(super) title: &'static str,
    pub(super) selected: bool,
}

/// One option of the "Select best by" select.
pub(super) struct SelectChoice {
    pub(super) value: &'static str,
    pub(super) title: &'static str,
    pub(super) hint: &'static str,
    pub(super) selected: bool,
}

/// A licence notice shared by some families (shown once under the size grid).
pub(super) struct NoticeRow {
    pub(super) families: String,
    pub(super) notice: &'static str,
}

/// One inference-latency class of the legend (`light`, its explanation).
pub(super) struct LatencyRow {
    pub(super) weight: &'static str,
    pub(super) text: &'static str,
}

/// One checkbox of the Train form's Benchmark devices fieldset.
pub(super) struct BenchDeviceChoice {
    /// Canonical spec (`ort:cuda:0`; the form's `benchmark_device`).
    pub(super) value: String,
    pub(super) label: String,
    pub(super) checked: bool,
    /// Saved but not runnable on this machine now (kept so a save does not drop it silently).
    pub(super) unavailable: bool,
}

/// The Benchmark devices checkboxes: every runnable device of this machine, ticked when in
/// `saved` (`training.benchmark_devices`), then saved ones that cannot run here; and what none
/// ticked means (the `auto` pick for a model without its own device).
fn bench_device_choices(state: &AppState, saved: &[String]) -> (Vec<BenchDeviceChoice>, String) {
    let sel = crate::server::devices::devices_snapshot(state).selection;
    let mut v: Vec<BenchDeviceChoice> = sel
        .options
        .iter()
        .filter(|o| o.runnable)
        .map(|o| {
            let value = o.spec.to_string();
            BenchDeviceChoice {
                checked: saved.contains(&value),
                label: o.label.clone(),
                value,
                unavailable: false,
            }
        })
        .collect();
    for d in saved {
        if !v.iter().any(|c| &c.value == d) {
            v.push(BenchDeviceChoice {
                value: d.clone(),
                label: "not runnable on this machine now".into(),
                checked: true,
                unavailable: true,
            });
        }
    }
    let auto = sel
        .auto_pick()
        .map(|o| format!("{} ({})", o.spec, o.label))
        .unwrap_or_else(|| "none runnable".into());
    (v, auto)
}

/// One checkbox of the Train form's Runs fieldset.
pub(super) struct SceneChoice {
    /// The canonical filter (`all`, `day`, `night+ir`, `night`, `ir`; the form's `scene`).
    pub(super) value: &'static str,
    pub(super) title: &'static str,
    pub(super) describe: &'static str,
    /// The model-name prefix (`custom`, `day`, `night`, ...), for the sticky bar's runs line.
    pub(super) prefix: &'static str,
    /// Shown at once (else under "Other").
    pub(super) preset: bool,
}

/// The Runs checkboxes: the presets (mixed, day, night and IR), then night only and IR only.
pub(in crate::server::train::runs) const SCENE_CHOICES: [(SceneFilter, &str, bool); 5] = [
    (SceneFilter::ALL_SCENES, "All scenes (mixed)", true),
    (SceneFilter::DAY, "Day", true),
    (SceneFilter::NIGHT_IR, "Night and IR", true),
    (SceneFilter::new(false, true, false), "Night only", false),
    (SceneFilter::new(false, false, true), "IR only", false),
];

/// One axis checkbox of the Train form's Balance fieldset.
pub(super) struct BalanceChoice {
    /// `class`, `scene`, `camera`, `camera-day` (the form's `balance`).
    pub(super) value: &'static str,
    pub(super) title: &'static str,
    pub(super) hint: &'static str,
    pub(super) checked: bool,
}

/// The Balance fieldset's defaults: `training.balance` when set, else off.
pub(super) struct BalanceView {
    pub(super) axes: Vec<BalanceChoice>,
    pub(super) on: bool,
    pub(super) gentle: bool,
    pub(super) full: bool,
    /// A configured strength other than 0.5 and 1 (a third radio, checked).
    pub(super) custom: Option<String>,
    pub(super) max_repeat: u32,
    pub(super) most: u32,
    pub(super) cap_on: bool,
    pub(super) cap: String,
}

impl BalanceView {
    fn of(b: Option<&Balance>) -> Self {
        use crate::training::dataset::balance::{DEFAULT_CAP, MAX_REPEAT};
        let d = Balance::default();
        let b = b.unwrap_or(&d);
        let s = b.strength;
        Self {
            axes: BalanceAxis::ALL
                .iter()
                .map(|&a| BalanceChoice {
                    value: a.as_str(),
                    title: match a {
                        BalanceAxis::Class => "Class",
                        BalanceAxis::Scene => "Scene",
                        BalanceAxis::Camera => "Camera",
                        BalanceAxis::CameraDay => "Camera + day",
                    },
                    hint: a.describe(),
                    checked: b.axes.contains(&a),
                })
                .collect(),
            on: !b.is_off(),
            gentle: s == 0.5,
            full: s == 1.0,
            custom: (s != 0.5 && s != 1.0).then(|| crate::config::clean_f32(s).to_string()),
            max_repeat: b.max_repeat,
            most: MAX_REPEAT,
            cap_on: b.cap_dominant.is_some(),
            cap: crate::config::clean_f32(b.cap_dominant.unwrap_or(DEFAULT_CAP)).to_string(),
        }
    }
}

pub(super) struct DatasetRow {
    pub(super) path: String,
    /// When it was exported, or the folder's name ([`crate::server::train::ExportRow`]).
    pub(super) when: String,
    /// Its frames, when it has an export report.
    pub(super) frames: Option<u64>,
    /// [`crate::server::train::ExportRow::report_unread`].
    pub(super) report_unread: bool,
    /// "17 train, 9 held out".
    pub(super) split: String,
    /// "person 27, bicycle 1".
    pub(super) classes: String,
    pub(super) exists: bool,
    /// In `training.datasets` (else found under `<training dir>/exports`).
    pub(super) saved: bool,
}

impl DatasetRow {
    fn of(path: String, dir: &std::path::Path, exists: bool, saved: bool) -> Self {
        let r = crate::server::train::export_row(dir);
        Self {
            path,
            when: r.when,
            frames: r.frames,
            report_unread: r.report_unread,
            split: r.split,
            classes: r.classes,
            exists,
            saved,
        }
    }
}

/// The Train tab (`train/train.html`).
#[derive(Template)]
#[template(path = "train/train.html")]
pub(in crate::server) struct TrainTab {
    pub(super) shared: TrainPage,
    available: bool,
    summary: String,
    reasons: Vec<String>,
    env_ready: bool,
    env_note: String,
    /// "the training environment (about 450 MB)": what the Train confirmation names.
    env_download: String,
    allow_large: bool,
    /// The GPUs the PyTorch jobs may run on, the automatic pick first; empty = nothing to choose
    /// (one GPU, Apple silicon, none): the selects are not shown.
    gpu_choices: Vec<GpuChoice>,
    /// What a GPU on another PyTorch build than the automatic pick's would download
    /// (`PyTorch cu130, about 3.1 GB, for NVIDIA GeForce RTX 5090`), when not set up.
    other_env: Option<String>,
    datasets: Vec<DatasetRow>,
    families: Vec<FamilyRow>,
    /// Most sizes of a family (the grid's size columns).
    size_cols: usize,
    notices: Vec<NoticeRow>,
    latencies: Vec<LatencyRow>,
    /// `training.epochs`, blank = each family's recommendation.
    epochs: String,
    /// `training.patience`, blank = each family's recommendation.
    patience: String,
    /// `training.lr`, blank = each family's default.
    lr: String,
    /// Every family's default learning rate (the field's hint).
    lr_defaults: String,
    /// The LR schedule select, `training.lr_schedule` selected.
    lr_schedules: Vec<LrScheduleChoice>,
    /// Which schedules each family takes and its final factor (the Advanced hint).
    lr_schedule_hint: String,
    /// `training.lr_min_factor`, blank = each family's default.
    lr_min_factor: String,
    /// "Select best by": [`recipe::SELECT_METRICS`], `training.select_metric` selected.
    select_metrics: Vec<SelectChoice>,
    /// The selected choice's hint.
    select_hint: &'static str,
    scenes: Vec<SceneChoice>,
    balance: BalanceView,
    public_available: bool,
    /// The public night subset is downloaded (else mixing it in needs the large-download
    /// confirmation).
    public_installed: bool,
    /// Its download size (`926 MB`).
    public_size: String,
    extra_sets: Vec<&'static str>,
    /// The Benchmark devices checkboxes ([`bench_device_choices`]).
    bench_devices: Vec<BenchDeviceChoice>,
    /// What none ticked runs on: the device `auto` picks (a model without its own device).
    bench_auto: String,
    /// The models folder (where a trained model goes by default).
    models_dir: String,
    training_dir: String,
    /// The Dataset tab's exports under it, shown with the OS's one separator.
    exports_dir: String,
    /// `training.dir` as configured (empty = the default folder).
    training_dir_setting: String,
    /// The default training folder (`<data root>/training`).
    training_dir_default: String,
}

/// `light: runs on a CPU ...` -> (`light`, `runs on a CPU ...`).
pub(in crate::server::train::runs) fn latency_parts(
    hint: &'static str,
) -> (&'static str, &'static str) {
    hint.split_once(": ").unwrap_or(("", hint))
}

pub(super) fn train_tab(
    state: &AppState,
    page: TrainPage,
    config: &crate::config::Config,
    cap: &Capability,
) -> TrainTab {
    let (bench_devices, bench_auto) =
        bench_device_choices(state, &config.training.benchmark_devices);
    let paths = TrainPaths::for_config(config);
    let env = env_view(cap, &paths, Platform::current());
    let (families, size_cols) = family_rows(cap);
    let (select_metrics, select_hint) = select_choices(&config.training);
    TrainTab {
        shared: page,
        available: cap.available,
        summary: crate::text::capitalized(&cap.summary()),
        reasons: cap.reasons.clone(),
        env_ready: env.ready,
        env_note: env.note,
        env_download: env.download,
        gpu_choices: env.gpu_choices,
        other_env: env.other_env,
        allow_large: config.allow_large_downloads,
        datasets: dataset_rows(config),
        families,
        size_cols,
        notices: notice_rows(cap),
        latencies: latency_rows(cap),
        epochs: blank_or(config.training.epochs),
        patience: blank_or(config.training.patience),
        lr: blank_or(config.training.lr),
        lr_defaults: lr_defaults_text(),
        lr_schedules: lr_schedule_choices(config.training.lr_schedule),
        lr_schedule_hint: lr_schedule_hint_text(),
        lr_min_factor: blank_or(config.training.lr_min_factor),
        select_metrics,
        select_hint,
        scenes: scene_choices(),
        balance: BalanceView::of(config.training.balance.as_ref()),
        public_available: catalog::lila_night().is_some(),
        public_installed: crate::training::public_subset_installed(&config.data_root()),
        public_size: catalog::lila_night()
            .map(|r| catalog::format_size(r.size()))
            .unwrap_or_default(),
        extra_sets: EXTRA_SETS.to_vec(),
        bench_devices,
        bench_auto,
        models_dir: paths.export.models.display().to_string(),
        training_dir: one_separator(&crate::training::training_dir(config)),
        exports_dir: one_separator(&crate::training::training_dir(config).join("exports")),
        training_dir_setting: config
            .training
            .dir
            .as_ref()
            .map(|d| d.display().to_string())
            .unwrap_or_default(),
        training_dir_default: crate::training::config::TrainingConfig::default()
            .dir_in(&config.data_root())
            .display()
            .to_string(),
    }
}

/// The family / size grid of `cap`, and its number of size columns (the most sizes of a family;
/// shorter rows are padded).
fn family_rows(cap: &Capability) -> (Vec<FamilyRow>, usize) {
    let size_cols = cap
        .families
        .iter()
        .map(|f| f.sizes.len())
        .max()
        .unwrap_or(0);
    let families = cap
        .families
        .iter()
        .map(|f| FamilyRow {
            title: f.title,
            license: f.license,
            available: f.available,
            why: f.why.clone().unwrap_or_default(),
            pad: size_cols.saturating_sub(f.sizes.len()),
            recommended: {
                let r = recipe::recommended(f.family);
                format!(
                    "{} ep \u{b7} patience {} \u{b7} lr {}",
                    r.epochs,
                    r.patience,
                    recipe::default_lr_label(f.family)
                )
            },
            default_lr: recipe::default_lr_label(f.family),
            sizes: f
                .sizes
                .iter()
                .map(|z| {
                    let (estimate, short) = match (z.vram_mb, z.epoch_s_per_100, z.suggested_batch)
                    {
                        (Some(v), Some(t), Some(b)) => {
                            let gb = v as f64 / 1024.0;
                            let t = estimate::format_duration(t);
                            (
                                format!("~{gb:.1} GB at batch {b}, ~{t} / epoch / 100 images"),
                                format!("{gb:.1} GB \u{b7} batch {b} \u{b7} {t}"),
                            )
                        }
                        _ => (String::new(), String::new()),
                    };
                    SizeCell {
                        label: f.family.base_name(z.size),
                        size: z.size,
                        fits: z.fits,
                        estimate,
                        short,
                        weight: latency_parts(z.latency).0,
                        latency: z.latency,
                        why: z.why.clone().unwrap_or_default(),
                    }
                })
                .collect(),
        })
        .collect();
    (families, size_cols)
}

/// The licence notices of `cap`'s available families, each once, with the families it covers.
fn notice_rows(cap: &Capability) -> Vec<NoticeRow> {
    let mut notices: Vec<NoticeRow> = Vec::new();
    for f in cap.families.iter().filter(|f| f.available) {
        let n = f.family.notice();
        match notices.iter_mut().find(|r| r.notice == n) {
            Some(r) => {
                r.families.push_str(", ");
                r.families.push_str(f.title);
            }
            None => notices.push(NoticeRow {
                families: f.title.to_string(),
                notice: n,
            }),
        }
    }
    notices
}

/// The latency legend of `cap`'s sizes: each class once, light, medium, then heavy.
fn latency_rows(cap: &Capability) -> Vec<LatencyRow> {
    let mut latencies: Vec<LatencyRow> = Vec::new();
    for z in cap.families.iter().flat_map(|f| f.sizes.iter()) {
        let (weight, text) = latency_parts(z.latency);
        if !latencies.iter().any(|l| l.weight == weight) {
            latencies.push(LatencyRow { weight, text });
        }
    }
    latencies.sort_by_key(|l| match l.weight {
        "light" => 0,
        "medium" => 1,
        _ => 2,
    });
    latencies
}

/// The Datasets list: [`crate::training::offered_exports`], the one list of exports.
fn dataset_rows(config: &crate::config::Config) -> Vec<DatasetRow> {
    crate::training::offered_exports(config)
        .into_iter()
        .map(|o| {
            let exists = !o.saved || o.dir.is_dir();
            DatasetRow::of(o.path.display().to_string(), &o.dir, exists, o.saved)
        })
        .collect()
}

/// An optional setting as its field shows it: blank when unset.
fn blank_or<T: ToString>(v: Option<T>) -> String {
    v.map(|e| e.to_string()).unwrap_or_default()
}

/// The LR schedule select: `default` (`""`), then every schedule, `selected` marked.
fn lr_schedule_choices(selected: Option<recipe::LrSchedule>) -> Vec<LrScheduleChoice> {
    std::iter::once(("", "default"))
        .chain(
            recipe::LrSchedule::ALL
                .iter()
                .map(|s| (s.as_str(), s.as_str())),
        )
        .map(|(value, title)| LrScheduleChoice {
            value,
            title,
            selected: selected.map_or("", recipe::LrSchedule::as_str) == value,
        })
        .collect()
}

/// The "Select best by" select ([`recipe::SELECT_METRICS`]) with `training`'s metric selected,
/// and the selected one's hint.
fn select_choices(
    training: &crate::training::config::TrainingConfig,
) -> (Vec<SelectChoice>, &'static str) {
    let metric = training.select_metric_for(None);
    let choices = recipe::SELECT_METRICS
        .iter()
        .map(|o| SelectChoice {
            value: o.metric.id(),
            title: o.label,
            hint: o.hint,
            selected: metric == o.metric,
        })
        .collect();
    let hint = recipe::SELECT_METRICS
        .iter()
        .find(|o| metric == o.metric)
        .map_or("", |o| o.hint);
    (choices, hint)
}

/// The Runs checkboxes ([`SCENE_CHOICES`]).
fn scene_choices() -> Vec<SceneChoice> {
    SCENE_CHOICES
        .iter()
        .map(|(s, title, preset)| SceneChoice {
            value: s.as_str(),
            title,
            describe: s.describe(),
            prefix: s.label(),
            preset: *preset,
        })
        .collect()
}

/// One family of each trainer, with the families it stands for (hint texts).
const LR_GROUPS: [(catalog::TrainFamily, &str); 3] = [
    (catalog::TrainFamily::Yolo26, "YOLO"),
    (catalog::TrainFamily::Rfdetr, "RF-DETR"),
    (catalog::TrainFamily::Rtdetrv2, "RT-DETRv2 / D-FINE"),
];

/// "YOLO: auto (optimizer picks); RF-DETR: 1e-4 (5e-5 under 1000 unique frames); RT-DETRv2 /
/// D-FINE: 1e-4".
fn lr_defaults_text() -> String {
    LR_GROUPS
        .iter()
        .map(|(f, t)| format!("{t}: {}", recipe::default_lr_label(*f)))
        .collect::<Vec<_>>()
        .join("; ")
}

/// "YOLO: linear (default) or cosine, final factor 0.01; ...".
fn lr_schedule_hint_text() -> String {
    LR_GROUPS
        .iter()
        .map(|(f, t)| {
            let s = recipe::lr_schedules(*f);
            let others: Vec<&str> = s
                .allowed
                .iter()
                .filter(|x| **x != s.default)
                .map(|x| x.as_str())
                .collect();
            format!(
                "{t}: {} (default) or {}, final factor {}",
                s.default,
                others.join(" or "),
                s.min_factor
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests;
