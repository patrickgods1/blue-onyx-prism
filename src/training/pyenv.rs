//! What the import, auto-label and overlap jobs share: the training environment
//! (`tools/train-env`, set up by the export's code under its lock, [`setup`]), the verified downloads
//! of their checkpoints and footage ([`fetch_missing`], where each one goes: [`weights_dir`],
//! [`dataset_dir`]; the download loop [`fetch_all`], the setup's error [`env_error`] and progress
//! share [`setup_share`] and the cancel [`check`] are a training run's too), running a helper script in it with its `@<tag> {json}` events ([`run_script`]),
//! `scripts/autolabel.py`'s own check ([`self_check`]) and telling a cancel from a failure
//! ([`is_cancel`]).

use super::capability::Accelerator;
use super::task::TaskReport;
use crate::resources::catalog::{self, Platform, Resource};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::resources::export::{Cancelled, CommandRunner, ExportError, Fetcher, Progress, Stage};
use crate::resources::{hf_token, manager};
use anyhow::{Context, Result, anyhow, bail};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Fail with [`Cancelled`] when `cancel` is set.
pub fn check(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(anyhow!(Cancelled))
    } else {
        Ok(())
    }
}

/// Whether `e` is a cancel ([`Cancelled`] or the benchmark's).
pub fn is_cancel(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Cancelled>()) || crate::benchmark::is_cancelled(e)
}

/// Where a labeler checkpoint is installed: `tools/train-weights/<key>` (RF-DETR's training base
/// pin keeps its training directory).
pub fn weights_dir(paths: &TrainPaths, res: &Resource) -> PathBuf {
    paths.weights_dir(res)
}

/// Where pinned footage is installed: `<data root>/train-data/<key>`.
pub fn dataset_dir(root: &Path, res: &Resource) -> PathBuf {
    root.join(catalog::IMPORT_DATA_DEST)
        .join(catalog::install_key(res))
}

/// One stage report of a task: stage `step` of `steps` at `pct` percent.
pub fn stage(
    report: &mut dyn FnMut(TaskReport<'_>),
    name: &str,
    step: usize,
    steps: usize,
    pct: u8,
    detail: &str,
) {
    report(TaskReport::Stage {
        stage: name,
        step,
        steps,
        percent: super::task::overall(step, steps, pct),
        step_percent: pct,
        detail,
    });
}

/// The resources of `list` a fetch would download: not installed, and not every file on disk at
/// its pinned size either, which the download manager adopts by hash with no network.
fn to_download<'a>(
    list: &'a [(&'static Resource, PathBuf)],
) -> impl Iterator<Item = &'static Resource> + 'a {
    list.iter()
        .filter(|(r, d)| !manager::is_installed(r, d) && !hf_token::parts_present(r, d))
        .map(|(r, _)| *r)
}

/// Total size of the resources of `list` that have to be downloaded ([`to_download`]).
pub fn missing_bytes(list: &[(&'static Resource, PathBuf)]) -> u64 {
    to_download(list).map(Resource::size).sum()
}

/// Refuse a download over the large-download gate unless allowed (`--allow-large`, the page's
/// confirmation, or `allow_large_downloads`).
pub fn check_large(list: &[(&'static Resource, PathBuf)], allowed: bool) -> Result<()> {
    let bytes = missing_bytes(list);
    if bytes > 0 && catalog::is_large(bytes) && !allowed {
        let names: Vec<&str> = to_download(list).map(|r| r.title).collect();
        bail!(
            "this needs a large download ({}: {}); rerun with --allow-large (Train area: tick \
             the download confirmation) or enable allow_large_downloads",
            catalog::format_size(bytes),
            names.join(", ")
        );
    }
    Ok(())
}

/// Download (SHA-256 checked, through the download manager) every resource of `list` that is not
/// installed, reporting stage `step` of `steps` ([`fetch_all`]).
pub fn fetch_missing(
    fetcher: &dyn Fetcher,
    list: &[(&'static Resource, PathBuf)],
    report: &mut dyn FnMut(TaskReport<'_>),
    (name, step, steps): (&str, usize, usize),
    cancel: &AtomicBool,
) -> Result<()> {
    let downloaded = fetch_all(
        fetcher,
        list,
        &mut |pct, detail| stage(report, name, step, steps, pct, detail),
        cancel,
    )?;
    if !downloaded {
        stage(report, name, step, steps, 100, "already downloaded");
    }
    Ok(())
}

/// The verified download loop the jobs share (these tasks' [`fetch_missing`], a training run's
/// weights stage): every resource of `list` that is not installed, one after the other, through
/// the download manager. `on_progress(percent, detail)` gets the overall share of the bytes:
/// the resource's title before each, `"<title> <n> of <total> MB"` as bytes arrive. A resource
/// the manager does not then count as installed is an error; a cancel between two is
/// [`Cancelled`]. Returns false, without calling `on_progress`, when nothing was missing.
pub fn fetch_all(
    fetcher: &dyn Fetcher,
    list: &[(&'static Resource, PathBuf)],
    on_progress: &mut dyn FnMut(u8, &str),
    cancel: &AtomicBool,
) -> Result<bool> {
    let missing: Vec<&(&'static Resource, PathBuf)> = list
        .iter()
        .filter(|(r, d)| !manager::is_installed(r, d))
        .collect();
    if missing.is_empty() {
        return Ok(false);
    }
    let total: u64 = missing.iter().map(|(r, _)| r.size()).sum();
    let mut done = 0u64;
    for (r, dir) in missing {
        on_progress(manager::percent(done, total), r.title);
        fetcher.fetch(
            r,
            dir,
            &mut |b, _| {
                let d = format!(
                    "{} {} of {} MB",
                    r.title,
                    (done + b) / 1_000_000,
                    total / 1_000_000
                );
                on_progress(manager::percent(done + b, total), &d);
            },
            cancel,
        )?;
        if !manager::is_installed(r, dir) {
            bail!(
                "{} is not complete in {} after the download",
                r.title,
                dir.display()
            );
        }
        done += r.size();
        check(cancel)?;
    }
    Ok(true)
}

/// The share of the training environment's setup an export progress report stands for, in
/// percent (may pass 100: callers cap it): the export bar's share of these stages ends at its
/// self-check (71%).
pub(crate) fn setup_share(stage: Stage, percent: Option<u8>) -> u32 {
    u32::from(stage.overall(percent)) * 100 / 71
}

/// A failed environment setup as the jobs report it: [`Cancelled`] for a cancel, else the
/// message, after `while <stage>: ` when the export named the stage it failed in.
pub(crate) fn env_error(e: ExportError) -> anyhow::Error {
    if e.cancelled {
        anyhow!(Cancelled)
    } else {
        anyhow!(
            "{}{}",
            e.stage
                .map(|s| format!("while {}: ", s.label()))
                .unwrap_or_default(),
            e.message
        )
    }
}

/// Set up the training environment for `accel`'s lane (uv, Python, the lock's packages; the
/// export's code under its lock), reporting stage `step` of `steps`.
#[allow(
    clippy::too_many_arguments,
    reason = "the environment, the two seams, the report and its stage, the cancel flag"
)]
pub fn setup(
    paths: &TrainPaths,
    platform: Platform,
    accel: &Accelerator,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(TaskReport<'_>),
    (name, step, steps): (&str, usize, usize),
    cancel: &AtomicBool,
) -> Result<()> {
    let any = catalog::AUTOLABEL_WEIGHTS
        .first()
        .ok_or_else(|| anyhow!("no labeler pins in this build"))?;
    let job = env::env_job(paths, any, platform);
    env::prepare_train_env(
        &job,
        accel.lane(),
        runner,
        fetcher,
        &mut |p| match p {
            Progress::Stage {
                stage: s,
                percent,
                detail,
            } => {
                // The last tenth of this stage is the script's own self-check.
                let pct = setup_share(s, percent).min(100) * 9 / 10;
                let d = format!("{}: {detail}", s.label());
                stage(
                    report,
                    name,
                    step,
                    steps,
                    u8::try_from(pct.min(100)).unwrap_or(100),
                    &d,
                );
            }
            Progress::Line { line, .. } => report(TaskReport::Line(line)),
        },
        cancel,
    )
    .map_err(env_error)?;
    Ok(())
}

/// The JSON of an event `@<tag> {json}` in `line` (None for other lines and bad JSON): the one
/// rule of the scripts' event lines, also the training's ([`super::progress::parse_line`]). The
/// marker `@<tag> ` may be anywhere in the line (a progress bar can precede it); the JSON is the
/// rest of the line after its first marker. The scripts print each event on a line of its own
/// (`"\n@<tag> " + json`), so for them this is the line-start rule.
pub fn parse_event(line: &str, tag: &str) -> Option<serde_json::Value> {
    let json = line
        .match_indices('@')
        .find_map(|(at, _)| line.get(at + 1..)?.strip_prefix(tag)?.strip_prefix(' '))?;
    serde_json::from_str(json.trim()).ok()
}

/// What a script's event callback gets: the event and the task's report (for progress).
pub type OnEvent<'a> = dyn FnMut(&serde_json::Value, &mut dyn FnMut(TaskReport<'_>)) + 'a;

/// Run `script args` in the training environment (offline flags, its caches), passing each
/// event `@<tag> {json}` to `on_event` (with `report`, for progress) and every other line to
/// the log. A failure is explained
/// like the training's (out of memory, missing kernels, ...).
#[allow(
    clippy::too_many_arguments,
    reason = "the environment, the command and its two output channels"
)]
pub fn run_script(
    runner: &dyn CommandRunner,
    paths: &TrainPaths,
    platform: Platform,
    cwd: &Path,
    timeout: Duration,
    args: Vec<OsString>,
    tag: &str,
    on_event: &mut OnEvent<'_>,
    report: &mut dyn FnMut(TaskReport<'_>),
    cancel: &AtomicBool,
) -> Result<()> {
    std::fs::create_dir_all(cwd).with_context(|| format!("creating {}", cwd.display()))?;
    let sam3 = args.iter().any(|a| a == "--sam3");
    let cmd = env::train_python_cmd(paths, platform, Stage::Export, cwd, timeout, args);
    runner
        .run(
            &cmd,
            &mut |l| match parse_event(l, tag) {
                Some(ev) => on_event(&ev, report),
                None => report(TaskReport::Line(l)),
            },
            cancel,
        )
        .map_err(|e| {
            if e.downcast_ref::<Cancelled>().is_some() {
                return e;
            }
            if let Some(why) = e
                .downcast_ref::<crate::resources::export::ChildFailed>()
                .and_then(|c| gpu_failure(&c.lines, tag, sam3))
            {
                return e.context(why);
            }
            env::explain_train_failure(e, paths, platform, task_name(tag))
        })
}

/// Run `scripts/autolabel.py --self-check` (the imports and its own tests), reporting nothing but
/// the log; an error when it fails or did not run its tests.
pub fn self_check(
    runner: &dyn CommandRunner,
    paths: &TrainPaths,
    platform: Platform,
    script: &Path,
    report: &mut dyn FnMut(TaskReport<'_>),
    cancel: &AtomicBool,
) -> Result<()> {
    let mut passed = None;
    run_script(
        runner,
        paths,
        platform,
        &paths.scripts,
        Duration::from_secs(15 * 60),
        vec![script.as_os_str().to_owned(), "--self-check".into()],
        "autolabel",
        &mut |ev, _| {
            if ev.get("event").and_then(serde_json::Value::as_str) == Some("self_test") {
                passed = ev.get("passed").and_then(serde_json::Value::as_u64);
            }
        },
        report,
        cancel,
    )
    .context("the auto-labeler's self-check failed")?;
    if passed.is_none() {
        bail!("the auto-labeler's self-test did not run; the script is damaged");
    }
    Ok(())
}

/// What the failure messages call the script of event tag `tag`.
fn task_name(tag: &str) -> &'static str {
    match tag {
        "autolabel" => "auto-label",
        "overlaps" => "overlap check",
        "import" => "import",
        _ => "training",
    }
}

/// The likely cause of a failed helper script when it ran out of GPU memory (not when the host
/// ran out too: on Windows a CUDA allocation also fails when the system commit is exhausted;
/// left to the generic memory message). The rule training uses, [`super::oom::out_of_memory_line`].
/// `sam3`: a run with SAM 3, which `--gdino` is refused on.
fn gpu_failure(lines: &[String], tag: &str, sam3: bool) -> Option<String> {
    let l = super::oom::out_of_memory_line(lines)?;
    let fix = if tag == "overlaps" {
        "close other programs that use the GPU (the check needs about 500 MB of it) and run it \
         again; it keeps the finished pairs"
    } else if sam3 {
        "SAM 3 comes in one size, so use a smaller VLM (--vlm qwen3-vl-2b or none) or --no-siglip, \
         close other programs that use the GPU, or leave SAM 3 out (no --sam3)"
    } else {
        "use a smaller labeler (--gdino tiny, --vlm qwen3-vl-2b or none) or close other programs \
         that use the GPU"
    };
    Some(format!("the GPU ran out of memory ({}): {fix}", l.trim()))
}

#[cfg(test)]
mod tests;
