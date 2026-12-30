//! `train import`, `autolabel`, `overlaps` and `refine`: the request each makes of its options, the
//! import's follow-ups ([`ImportChain`]), and running the tasks on a queue of this process
//! ([`run_tasks_cli`]).

use super::args::{AutolabelArgs, ImportArgs, OverlapsArgs, RefineArgs};
use super::follow;
use crate::config::Config;
use crate::training::capability::Capability;
use crate::training::service::{RunState, TrainingService};
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// What `train import` runs after the import ([`import_chain`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ImportChain {
    /// The auto-label run of the imported frames (its frames are set by
    /// [`super::super::autolabel::plan_after_import`]).
    pub autolabel: Option<super::super::autolabel::AutolabelRequest>,
    pub reject_below: Option<f32>,
    pub accept_auto: bool,
    pub review_folder: bool,
}

/// The follow-up options of `a`, checked: --reject-below and --accept-auto need the
/// auto-label, --review-folder needs --out-dir.
pub fn import_chain(a: &ImportArgs) -> Result<ImportChain> {
    use super::super::autolabel::{AutolabelRequest, FrameFilter};
    let autolabel = a.autolabel || a.autolabel_with_model.is_some();
    if !autolabel && a.reject_below.is_some() {
        bail!("--reject-below applies to the auto-label of the import; add --autolabel");
    }
    if !autolabel && a.accept_auto {
        bail!("--accept-auto applies to the auto-label of the import; add --autolabel");
    }
    if let Some(v) = a.reject_below
        && !(v.is_finite() && (0.01..=1.0).contains(&v))
    {
        bail!("--reject-below must be between 0.01 and 1, got {v}");
    }
    if a.review_folder && a.out_dir.is_none() {
        bail!(
            "--review-folder points the Review tab at the import's folder; give it with \
             --out-dir (the default folder is the dataset folder the page shows already)"
        );
    }
    let request = autolabel
        .then(|| {
            let mut r = AutolabelRequest::new(FrameFilter::default());
            r.with_model = a.autolabel_with_model.clone();
            r.allow_large = a.allow_large;
            r.ignore_memory_check = a.ignore_memory_check;
            r.validate().map(|()| r)
        })
        .transpose()?;
    Ok(ImportChain {
        autolabel: request,
        reject_below: a.reject_below,
        accept_auto: a.accept_auto,
        review_folder: a.review_folder,
    })
}

/// The request of `train refine` `a`.
pub fn refine_request(a: &RefineArgs) -> Result<super::super::refine::RefineRequest> {
    let r = super::super::refine::RefineRequest {
        folds: a.folds,
        epochs: a.epochs,
        frames: super::super::refine::RefineFrames::parse(&a.frames)?,
        gpu: a.gpu.clone(),
        allow_large: a.allow_large,
        tighten: match (a.tighten, a.no_tighten) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        },
        model: a.with_model.clone(),
        ignore_memory_check: a.ignore_memory_check,
    };
    r.validate()?;
    Ok(r)
}

/// The import request of `a` (None for `--list-datasets`).
pub fn import_request(a: &ImportArgs) -> Result<Option<super::super::import::ImportRequest>> {
    use super::super::import::{ImportRequest, ImportSource};
    let source = match (&a.path, &a.url, &a.dataset) {
        (Some(p), None, None) => ImportSource::Path(p.clone()),
        (None, Some(u), None) => ImportSource::Url(u.clone()),
        (None, None, Some(d)) => ImportSource::Dataset(d.clone()),
        (None, None, None) => return Ok(None),
        _ => bail!("give one of --path, --url or --dataset"),
    };
    let mut r = ImportRequest::new(source);
    r.camera = a.camera.clone();
    r.frames = a.frames;
    r.scene_threshold = a.scene;
    r.max_fps = a.max_fps;
    r.every_s = a.every;
    r.dedup_hamming = a.dedup;
    r.dedup_window_s = a.dedup_window;
    r.selection = a.select;
    r.balance = !a.no_balance;
    r.license = a.license.clone();
    r.license_confirmed = a.confirm_license;
    r.max_candidates = a.max_candidates;
    r.workers = a.workers;
    r.hwaccel = a.hwaccel;
    r.allow_large = a.allow_large;
    r.keep_work = a.keep_work;
    r.out_dir = a.out_dir.clone();
    r.ignore_memory_check = a.ignore_memory_check;
    r.validate()?;
    Ok(Some(r))
}

/// The auto-label request of `a`.
pub fn autolabel_request(a: &AutolabelArgs) -> Result<super::super::autolabel::AutolabelRequest> {
    use super::super::autolabel::{
        AutolabelRequest, FrameFilter, GdinoSize, VlmSize, default_status,
    };
    let mut r = AutolabelRequest::new(FrameFilter::parse(
        &a.frames,
        default_status(a.with_model.is_some()),
    )?);
    r.gdino = match a.gdino.trim() {
        "off" | "none" | "" => None,
        g => Some(
            GdinoSize::parse(g)
                .with_context(|| format!("--gdino: '{g}' is not tiny, base, large or off"))?,
        ),
    };
    if a.sam3 {
        // `--gdino` itself is refused when parsing; this is its default.
        r.gdino = None;
        r.sam3 = true;
    }
    if let Some(t) = a.sam3_threshold {
        r.sam3_threshold = t;
    }
    r.vlm = match a.vlm.trim() {
        "off" | "none" | "" => None,
        v => Some(
            VlmSize::parse(v).with_context(|| format!("--vlm: '{v}' is not 2b, 4b, 8b or off"))?,
        ),
    };
    r.rfdetr = !a.no_rfdetr;
    r.siglip = !a.no_siglip;
    r.vlm_batch = !a.no_vlm_batch;
    r.vlm_min_score = if a.vlm_all_boxes {
        None
    } else {
        a.vlm_min_score.or(r.vlm_min_score)
    };
    r.prefetch = !a.no_prefetch;
    r.keep_on_cancel = !a.discard_on_cancel;
    if let Some(m) = &a.night_enhance {
        r.night_enhance = Some(
            m.parse::<crate::model::enhance::Preprocess>()
                .map_err(|e| anyhow::anyhow!("--night-enhance: {e}"))?,
        );
    }
    r.mdv6 = a.mdv6;
    if let Some(t) = a.mdv6_threshold {
        r.mdv6_threshold = t;
    }
    r.missing_unreviewed = !a.missing_reviewed_only;
    if let Some(n) = a.missing_unreviewed_limit {
        r.missing_unreviewed_limit = n;
    }
    r.with_model = a.with_model.clone();
    r.threshold = a.threshold;
    r.device = a.device.clone();
    r.gpu = a.gpu.clone();
    r.model_accept_score = a.accept_score_model;
    r.missing_only = a.missing_only;
    r.confirm_license = a.confirm_license;
    r.classes = (!a.classes.is_empty()).then(|| a.classes.clone());
    r.allow_large = a.allow_large;
    r.ignore_memory_check = a.ignore_memory_check;
    r.validate()?;
    Ok(r)
}

/// Run one import or auto-label task on a queue of this process, printing its progress; true
/// when it finished.
fn run_task_cli(
    config: &Config,
    task: Box<dyn super::super::task::Task>,
    verbose: bool,
) -> Result<bool> {
    let recs = run_tasks_cli(config, vec![task], verbose)?;
    Ok(recs
        .first()
        .and_then(Option::as_ref)
        .is_some_and(|r| r.state == RunState::Done))
}

/// Run `tasks` in order on a queue of this process (a task that follows another is skipped
/// there when that one failed), printing their progress; their final records (None when one
/// vanished). Ctrl-C cancels the running one and the ones that follow it.
fn run_tasks_cli(
    config: &Config,
    tasks: Vec<Box<dyn super::super::task::Task>>,
    verbose: bool,
) -> Result<Vec<Option<super::super::task::TaskRecord>>> {
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    // Refused, before anything is written, while the service's queue owns the training folder.
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        Arc::new(super::super::job::NoHooks),
        super::super::runs_file(config),
        super::super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the job");
    let mut ids = Vec::new();
    for t in tasks {
        match svc.enqueue_task(t) {
            Ok(id) => ids.push(id),
            Err(e) => {
                for id in &ids {
                    svc.cancel(id);
                }
                svc.shutdown();
                bail!(e);
            }
        }
    }
    let mut out = Vec::new();
    for id in &ids {
        out.push(watch_task(&svc, id, &cancel, verbose));
    }
    svc.shutdown();
    Ok(out)
}

/// How a task reads to [`follow::follow`]: "<percent>% <describe>", a new line at once on a new
/// step (from `usize::MAX`, before any).
pub(super) fn task_shown(r: &super::super::task::TaskRecord) -> follow::Shown<'_, usize> {
    follow::Shown {
        busy: r.state.is_busy(),
        running: r.state == RunState::Running,
        line: format!("{:>3}% {}", r.percent, r.describe()),
        key: r.step,
        log: &r.log,
    }
}

/// Follow task `id` until it is no longer busy, printing its progress and outcome.
fn watch_task(
    svc: &TrainingService,
    id: &str,
    cancel: &AtomicBool,
    verbose: bool,
) -> Option<super::super::task::TaskRecord> {
    // One line per stage, else at most every 10 s.
    let r = follow::follow(
        || svc.wait_task_logged(id, Duration::from_secs(1)),
        task_shown,
        usize::MAX,
        cancel,
        &|| {
            svc.cancel(id);
        },
        verbose,
        &mut |_| {},
        &mut |l| eprintln!("{l}"),
    )?;
    println!("{}: {}", r.title, r.describe());
    if let Some(res) = &r.result {
        if let Some(w) = res["warnings"].as_array() {
            for x in w {
                println!("  warning: {}", x.as_str().unwrap_or_default());
            }
        }
        if let Some(s) = res["sample"].as_array().filter(|s| !s.is_empty()) {
            println!("  frames, for example:");
            for x in s.iter().take(5) {
                println!("    {}", x.as_str().unwrap_or_default());
            }
        }
    }
    Some(r)
}

/// Whether task `i` of an import chain ended well: Done, or (the auto-label) not run because
/// the import wrote no new frame.
pub(super) fn chain_ok(i: usize, r: Option<&super::super::task::TaskRecord>) -> bool {
    r.is_some_and(|r| {
        r.state == RunState::Done
            || (i > 0
                && r.state == RunState::Cancelled
                && r.summary.as_deref() == Some(super::super::autolabel::NO_NEW_FRAMES))
    })
}

/// The import `train import` runs ([`super::super::import::plan_import`]). While a folder chosen as
/// `collect.dir` or `collect.review_dir` is not there, it goes only into a folder that is: only the
/// service remembers that it saw the chosen one, and a new folder could be that one in the place of a
/// drive that is gone (paths do not tell). The service would go on collecting there, and a training run
/// would read an empty list of held-out days.
pub(super) fn plan_import(
    config: &Config,
    req: super::super::import::ImportRequest,
    cap: &Capability,
) -> Result<super::super::import::ImportJob> {
    let job = super::super::import::plan_import(config, req, cap)?;
    let dir = &job.dataset_dir;
    let c = &config.collect;
    for (key, chosen) in [
        ("collect.dir", &c.dir),
        ("collect.review_dir", &c.review_dir),
    ] {
        let Some(chosen) = chosen.as_deref().filter(|d| !d.as_os_str().is_empty()) else {
            continue;
        };
        let chosen = config.data_path(chosen);
        if dir.is_dir() || chosen.is_dir() {
            continue;
        }
        let why = if chosen == *dir {
            format!("({key}) is not there; its drive may be gone")
        } else {
            format!(
                "is not there, and neither is {} ({key}); this could be the same folder on a drive that \
                 is gone",
                chosen.display()
            )
        };
        bail!(
            "the import's folder {} {why}. Connect the drive, or create the import's folder yourself if \
             it is new.",
            dir.display()
        );
    }
    Ok(job)
}

/// `train import` (and the auto-label it chains).
pub(super) fn cmd_import(config: &Config, path: &Path, a: &ImportArgs) -> Result<bool> {
    let Some(req) = import_request(a)? else {
        println!("Pinned footage (--dataset):");
        for r in crate::resources::catalog::IMPORT_DATASETS {
            println!(
                "  {:<14} {} ({}, {}): {}",
                crate::resources::catalog::install_key(r),
                r.title,
                r.license,
                crate::resources::catalog::format_size(r.size()),
                r.description
            );
        }
        let settings = crate::collect::CollectSettings::for_config(config);
        let dir = &settings.dir;
        if let Some(p) = settings.folder_problem() {
            println!("Imports: not known. {p}");
            return Ok(true);
        }
        let imports = super::super::import::write::read_imports(dir);
        println!("Imports in {}: {}", dir.display(), imports.len());
        for i in imports.iter().rev().take(20) {
            println!(
                "  {}  {} frames  {}  ({})",
                i.id, i.frames, i.source, i.license
            );
        }
        return Ok(true);
    };
    let chain = import_chain(a)?;
    let cap = super::super::capability_now();
    let mut job = plan_import(config, req, &cap)?;
    // The folder switch and a model the auto-label adds go to the config file.
    let writer: Arc<dyn super::super::autolabel::models::ConfigWriter> =
        Arc::new(super::super::autolabel::models::FileConfigWriter {
            path: path.to_path_buf(),
        });
    let finish = super::super::finish::Finish {
        reject_below: chain.reject_below,
        accept_auto: chain.accept_auto,
        review_folder: chain.review_folder.then(|| job.dataset_dir.clone()),
        config_writer: Some(writer.clone()),
    };
    let finish = (!finish.is_empty()).then_some(finish);
    // Planned before anything runs: a bad auto-label setting imports nothing.
    let autolabel = match chain.autolabel {
        Some(r) => {
            let mut al = super::super::autolabel::plan_after_import(config, path, r, &cap, &job)
                .context("auto-label of the import (nothing was imported)")?;
            al.config_writer = Some(writer);
            al.finish = finish;
            Some(al)
        }
        None => {
            job.finish = finish;
            None
        }
    };
    eprintln!(
        "importing {} into {} (licence: {}){}",
        job.request.source.describe(),
        job.dataset_dir.display(),
        if job.license.is_empty() {
            "the dataset's"
        } else {
            &job.license
        },
        if autolabel.is_some() {
            ", then auto-labelling its frames"
        } else {
            ""
        }
    );
    let mut tasks: Vec<Box<dyn super::super::task::Task>> = vec![Box::new(job)];
    if let Some(al) = autolabel {
        tasks.push(Box::new(al));
    }
    let n = tasks.len();
    let recs = run_tasks_cli(config, tasks, a.verbose)?;
    Ok(recs.len() == n
        && recs
            .iter()
            .enumerate()
            .all(|(i, r)| chain_ok(i, r.as_ref())))
}

/// `train autolabel`.
pub(super) fn cmd_autolabel(config: &Config, path: &Path, a: &AutolabelArgs) -> Result<bool> {
    let req = autolabel_request(a)?;
    if a.dry_run {
        println!(
            "{}",
            autolabel_dry_run_text(&super::super::autolabel::preview_autolabel(config, req)?)
        );
        return Ok(true);
    }
    let cap = super::super::capability_now();
    let mut job = super::super::autolabel::plan_autolabel(config, path, req, &cap)?;
    // A local or catalog model is added to the config file (disabled).
    job.config_writer = Some(Arc::new(
        super::super::autolabel::models::FileConfigWriter {
            path: path.to_path_buf(),
        },
    ));
    eprintln!(
        "{} in {}",
        super::super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    run_task_cli(config, Box::new(job), a.verbose)
}

/// `train overlaps`.
pub(super) fn cmd_overlaps(config: &Config, a: &OverlapsArgs) -> Result<bool> {
    let mut req = super::super::overlaps::OverlapsRequest::parse(&a.frames)?;
    req.gpu.clone_from(&a.gpu);
    req.allow_large = a.allow_large;
    req.ignore_memory_check = a.ignore_memory_check;
    let cap = super::super::capability_now();
    let job = super::super::overlaps::plan_overlaps(config, req, &cap)?;
    eprintln!(
        "{} in {}",
        super::super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    if a.dry_run {
        let s = job.select()?;
        println!(
            "{} frames, {} pairs to check ({} of classes RF-DETR cannot see), {} crops; {} \
             pairs answered before, {} frames skipped or checked by a reviewer",
            s.frame_count, s.pairs, s.no_zoom, s.crops, s.answered, s.passed_over
        );
        if let Some(t) = super::super::autolabel::preview::unread_text(s.unreadable) {
            println!("warning: {t}");
        }
        if s.crops > 0
            && let Some(why) =
                super::super::overlaps::job::commit_problem((job.headroom)().as_ref())
        {
            println!("warning: it would be refused if it started now: {why}");
        }
        return Ok(true);
    }
    run_task_cli(config, Box::new(job), a.verbose)
}

/// `train refine`.
pub(super) fn cmd_refine(config: &Config, a: &RefineArgs) -> Result<bool> {
    let req = refine_request(a)?;
    let cap = super::super::capability_now();
    if a.dry_run {
        let p = super::super::refine::preview(config, &req, &cap)?;
        print!("{}", super::super::refine::preview_text(&p));
        return Ok(p.refused.is_none());
    }
    // An explicit command asks nothing, but says what a rerun replaces before it starts
    // (the page asks; `refine::start_warnings`).
    let p = super::super::refine::preview(config, &req, &cap)?;
    let job = super::super::refine::plan_refine(config, req, &cap)?;
    let family = job.train.as_ref().map(|t| t.request.recipe.family);
    for w in super::super::refine::start_warnings(&p, family) {
        eprintln!("warning: {w}");
    }
    eprintln!(
        "{} in {}",
        super::super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    run_task_cli(config, Box::new(job), a.verbose)
}

/// `train autolabel --dry-run`: the preview's folder, sentences and warnings. Pure.
pub(super) fn autolabel_dry_run_text(
    p: &super::super::autolabel::preview::AutolabelPreview,
) -> String {
    let mut t = format!("{}: {}\n{}", p.dir, p.filter, p.summary);
    for w in &p.warnings {
        t.push_str(&format!("\nwarning: {w}"));
    }
    t
}
