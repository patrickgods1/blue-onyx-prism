//! `train prepare` and `train classes`: the datasets of a run read without training. The dry run's text
//! ([`dry_run_text`]), the class table, and the public night subset's download.

use super::args::{ClassesArgs, DataArgs};
use crate::config::Config;
use crate::resources::catalog;
use crate::resources::export::train::TrainPaths;
use crate::training::dataset::{self, SceneFilter};
use crate::training::job::TrainRequest;
use crate::training::preflight;
use crate::training::recipe::TrainRecipe;
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

/// `train prepare`.
pub(super) fn cmd_prepare(
    config: &Config,
    data: &DataArgs,
    out: Option<PathBuf>,
    dry_run: bool,
    allow_large: bool,
) -> Result<bool> {
    // A folder in the training folder would be made in the place of its drive.
    if let Some(out) = out.as_deref().filter(|_| !dry_run)
        && std::path::absolute(out)?.starts_with(super::super::training_dir(config))
        && let Some(why) = super::super::folder_problem(config)
    {
        bail!("not prepared: {why}");
    }
    let [scene] = data.scenes()[..] else {
        bail!("prepare takes one --scene (train run compares several)");
    };
    // `--static-cap` and `--ignore` over the config's (in memory only).
    let config = data.with_plan_flags(config);
    if dry_run {
        let request = preview_request(&config, data, scene)?;
        // No model: the run's input size is not known (its placeholder recipe's is not).
        let options = dataset::Options {
            imgsz: None,
            ..super::super::options_for(&config, &request)?
        };
        let p = super::super::preview_with(&config, &request, options)?;
        println!("{}", dry_run_text(&p.plan, &p.sources, &request.balance));
        let unreviewed = super::super::unreviewed_frames(&config);
        let mut report = preflight::report(&p.plan, &p.sources, &p.options, unreviewed);
        report.memory = preflight::memory(
            std::slice::from_ref(&request.recipe),
            config.training.workers.map_or(
                super::super::job::Workers::Auto,
                super::super::job::Workers::Fixed,
            ),
            super::super::commit::now().as_ref(),
        );
        print!("{}", preflight::text(&report));
        let needs = preflight::run_needs(
            &p.plan,
            &p.sources,
            &request.recipe,
            &super::super::training_dir(&config).join("preview"),
            &TrainPaths::for_config(&config).export.models,
        )?;
        for n in preflight::combine(needs) {
            let s = super::super::import::disk::space(&n.dir);
            println!("disk: {}", preflight::disk_line(&n, s).text);
        }
        return Ok(true);
    }
    let Some(out) = out else {
        bail!("--out <folder> is required (or --dry-run)");
    };
    // Before a large download, not only when it is written.
    dataset::check_empty(&out)?;
    let allow_large = allow_large || config.allow_large_downloads;
    let (sources, opts) = read_sources(&config, data, scene, allow_large)?;
    let plan = preflight::planned(&sources, &opts)?;
    let prepared = dataset::write(&sources, &plan, &opts, &out)?;
    if let Some(note) = dataset::static_cap_note(&plan.stats, opts.static_cap) {
        println!("{note}");
    }
    if let Some(note) = dataset::static_cap_idle_note(&plan.classes, opts.static_cap) {
        println!("{note}");
    }
    println!(
        "{}: {} training, {} validation, {} held-out images; classes: {}",
        out.display(),
        prepared.train_images,
        prepared.valid_images,
        prepared.heldout_images,
        prepared.classes.join(", ")
    );
    if let Some(t) = dataset::valid_groups_text(&prepared.valid_groups) {
        println!("{t}");
    }
    if let Some(b) = &prepared.balance_summary {
        println!("balanced: {b}");
    }
    if let Some(h) = &prepared.heldout_dir {
        println!("held-out benchmark set: dir:{}", h.display());
    }
    for w in &prepared.warnings {
        println!("warning: {w}");
    }
    Ok(true)
}

/// `train classes`.
pub(super) fn cmd_classes(config: &Config, a: &ClassesArgs) -> Result<bool> {
    let dirs = if a.datasets.is_empty() {
        config.training.datasets.clone()
    } else {
        a.datasets.clone()
    };
    if dirs.is_empty() {
        bail!("no dataset: pass --dataset <review export folder> or set training.datasets");
    }
    let mut sources = Vec::new();
    for d in dirs {
        sources.push(dataset::read_export(&config.data_path(&d))?);
    }
    let rename: BTreeMap<String, String> = a.rename.iter().cloned().collect();
    let inv = dataset::inventory(&sources, &rename);
    if a.json {
        println!("{}", classes_json(&inv, a.scene)?);
    } else {
        print!("{}", classes_text(&inv, a.scene));
    }
    Ok(true)
}

/// Boxes of `c` in the scenes of `f` (unknown-scene boxes only for `all`).
fn boxes_in_scope(c: &dataset::ClassCount, f: SceneFilter) -> usize {
    let s = &c.by_scene;
    if f.is_all() {
        return c.boxes;
    }
    [(f.day, s.day), (f.night, s.night), (f.ir, s.ir)]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, n)| n)
        .sum()
}

/// `train classes` as a table; `scene` adds the "in scope" column.
pub(super) fn classes_text(inv: &[dataset::ClassCount], scene: Option<SceneFilter>) -> String {
    if inv.is_empty() {
        return "no classes in these datasets\n".to_string();
    }
    let w = inv.iter().map(|c| c.name.len()).max().unwrap_or(5).max(5);
    let mut s = format!(
        "{:<w$}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}",
        "class", "boxes", "frames", "day", "night", "ir", "unknown"
    );
    if let Some(f) = scene {
        s.push_str(&format!("  {:>8}", format!("in {}", f.as_str())));
    }
    s.push('\n');
    for c in inv {
        s.push_str(&format!(
            "{:<w$}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}",
            c.name,
            c.boxes,
            c.frames,
            c.by_scene.day,
            c.by_scene.night,
            c.by_scene.ir,
            c.by_scene.unknown
        ));
        if let Some(f) = scene {
            s.push_str(&format!("  {:>8}", boxes_in_scope(c, f)));
        }
        s.push('\n');
    }
    s
}

pub(super) fn classes_json(
    inv: &[dataset::ClassCount],
    scene: Option<SceneFilter>,
) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Row<'a> {
        #[serde(flatten)]
        class: &'a dataset::ClassCount,
        #[serde(skip_serializing_if = "Option::is_none")]
        in_scope: Option<usize>,
    }
    let rows: Vec<Row> = inv
        .iter()
        .map(|c| Row {
            class: c,
            in_scope: scene.map(|f| boxes_in_scope(c, f)),
        })
        .collect();
    Ok(serde_json::to_string_pretty(&rows)?)
}

/// `train prepare --public`: download the public night subset when it is missing, behind the
/// large-download gate ([`super::super::check_public_download`]).
fn fetch_public(config: &Config, allowed: bool) -> Result<()> {
    use crate::resources::export::Fetcher;
    let root = config.data_root();
    super::super::check_public_download(&root, allowed)?;
    if super::super::public_subset_installed(&root) {
        return Ok(());
    }
    let r = catalog::lila_night().context("the public night subset is not pinned in this build")?;
    eprintln!(
        "downloading {} ({})",
        r.title,
        catalog::format_size(r.size())
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the download");
    crate::resources::export::cli_fetcher(&root).fetch(
        r,
        &super::super::public_subset_dir(&root),
        &mut |_, _| {},
        &cancel,
    )
}

/// The request `train prepare --dry-run` plans: the data flags and the config's training
/// defaults (the recipe does not matter for the plan).
fn preview_request(config: &Config, data: &DataArgs, scene: SceneFilter) -> Result<TrainRequest> {
    Ok(TrainRequest {
        recipe: TrainRecipe::new(catalog::TrainFamily::Yolo26, "n")?,
        datasets: data.datasets.clone(),
        include_public: data.public,
        scene,
        classes: data.class_list(),
        rename: data.rename.iter().cloned().collect(),
        benchmark_sets: Vec::new(),
        benchmark_devices: Vec::new(),
        allow_large: false,
        install_dir: None,
        gpu: None,
        excluded: data.excluded,
        balance: data.balance(config)?,
        compare_group: None,
        train_seed: None,
        ignore_memory_check: false,
    })
}

/// Rows of a before / after table: `name  before -> after`, widest name first column.
fn before_after<'a>(
    out: &mut String,
    title: &str,
    unit: &str,
    rows: impl IntoIterator<Item = (&'a str, usize, usize)>,
) {
    let rows: Vec<_> = rows.into_iter().collect();
    if rows.is_empty() {
        return;
    }
    let w = rows.iter().map(|r| r.0.chars().count()).max().unwrap_or(0);
    out.push_str(&format!("{title} ({unit}, before -> after):\n"));
    for (name, b, a) in rows {
        out.push_str(&format!("  {name:<w$}  {b:>7} -> {a:<7}\n"));
    }
}

/// How many cameras / camera-days the dry run lists.
const DRY_RUN_TOP: usize = 10;

/// `train prepare --dry-run`: the split and, when balancing, what it does; last the warnings of the
/// read of `sources` and of the plan. Pure.
pub fn dry_run_text(
    plan: &dataset::Plan,
    sources: &[dataset::Source],
    balance: &dataset::Balance,
) -> String {
    let mut out = String::new();
    let warnings: String = dataset::source_warnings(sources)
        .iter()
        .chain(&plan.warnings)
        .map(|w| format!("warning: {w}\n"))
        .collect();
    out.push_str(&format!(
        "plan: {} training frames, {} validation, {} held-out; classes: {}\n",
        plan.train.len(),
        plan.valid.len(),
        plan.heldout.len(),
        plan.classes.join(", ")
    ));
    if let Some(t) = dataset::valid_groups_text(&plan.stats.valid_groups) {
        out.push_str(&format!("{t}\n"));
    }
    let Some(r) = &plan.balance else {
        if !plan.stats.train_boxes.is_empty() {
            out.push_str("training boxes per class:\n");
            for (c, n) in &plan.stats.train_boxes {
                out.push_str(&format!("  {c}: {n}\n"));
            }
        }
        out.push_str("balance: off\n");
        out.push_str(&warnings);
        return out;
    };
    out.push_str(&format!("balance: {}\n", balance.describe()));
    out.push_str(&format!(
        "images per epoch: {} -> {} ({} -> {} unique frames, {} capped, most repeats of a frame {})\n",
        r.before.images, r.after.images, r.frames_before, r.frames_after, r.dropped, r.max_repeat
    ));
    out.push_str(&format!(
        "empty frames: {:.1}% -> {:.1}% of the images\n",
        r.before.negative_share * 100.0,
        r.after.negative_share * 100.0
    ));
    let get = |m: &BTreeMap<String, usize>, k: &str| m.get(k).copied().unwrap_or(0);
    let mut classes = String::new();
    for c in r.before.boxes_per_class.keys() {
        classes.push_str(&format!(
            "  {c}: boxes {} -> {}, frames {} -> {}\n",
            get(&r.before.boxes_per_class, c),
            get(&r.after.boxes_per_class, c),
            get(&r.before.frames_per_class, c),
            get(&r.after.frames_per_class, c)
        ));
    }
    if !classes.is_empty() {
        out.push_str("per class:\n");
        out.push_str(&classes);
    }
    before_after(
        &mut out,
        "frames per scene",
        "images",
        r.before
            .frames_per_scene
            .iter()
            .map(|(k, b)| (k.as_str(), *b, get(&r.after.frames_per_scene, k))),
    );
    let mut cams: Vec<(&str, usize, usize)> = r
        .before
        .frames_per_camera
        .iter()
        .map(|(k, b)| (k.as_str(), *b, get(&r.after.frames_per_camera, k)))
        .collect();
    cams.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let more = cams.len().saturating_sub(DRY_RUN_TOP);
    cams.truncate(DRY_RUN_TOP);
    before_after(&mut out, "top cameras", "images", cams);
    if more > 0 {
        out.push_str(&format!("  ... and {more} more camera(s)\n"));
    }
    if balance.axes.contains(&dataset::BalanceAxis::CameraDay) {
        let after: BTreeMap<&str, usize> = r
            .after
            .camera_days
            .iter()
            .map(|(k, n)| (k.as_str(), *n))
            .collect();
        before_after(
            &mut out,
            "top camera-days",
            "images",
            r.before
                .camera_days
                .iter()
                .take(DRY_RUN_TOP)
                .map(|(k, b)| (k.as_str(), *b, after.get(k.as_str()).copied().unwrap_or(0))),
        );
    }
    out.push_str(&warnings);
    out
}

/// The sources and options of `train prepare`. The public subset comes last: a large download
/// (`allow_large`) must not come before a refusal of what is read here.
fn read_sources(
    config: &Config,
    data: &DataArgs,
    scene: SceneFilter,
    allow_large: bool,
) -> Result<(Vec<dataset::Source>, dataset::Options)> {
    let dirs: Vec<PathBuf> = if data.datasets.is_empty() {
        config.training.datasets.clone()
    } else {
        data.datasets.clone()
    };
    if dirs.is_empty() {
        bail!("no dataset: pass --dataset <review export folder> or set training.datasets");
    }
    let mut sources = Vec::new();
    for d in dirs {
        sources.push(dataset::read_export(&config.data_path(&d))?);
    }
    let t = &config.training;
    let opts = dataset::Options {
        classes: data.class_list(),
        rename: data.rename.iter().cloned().collect(),
        scene,
        excluded: data.excluded,
        negative_share: t.negative_share,
        heldout_share: t.heldout_share,
        oversample: t.oversample,
        balance: data.balance(config)?,
        static_cap: data.with_static_cap(config).training.static_cap_option(),
        ignore: data.with_plan_flags(config).training.ignore,
        size_floor: config.collect.size_floor,
        frozen_heldout: super::super::frozen_heldout(config)?,
        // `train prepare` names no model: the input size is not known.
        imgsz: None,
        ..dataset::Options::default()
    };
    if data.public {
        let m =
            catalog::lila_night_manifest().context("the public subset manifest does not parse")?;
        if catalog::lila_night().is_none() {
            bail!("the public night subset is not pinned in this build");
        }
        fetch_public(config, allow_large)?;
        sources.push(dataset::read_public_set(
            &super::super::public_subset_dir(&config.data_root()),
            m,
        )?);
    }
    Ok((sources, opts))
}
