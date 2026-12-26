//! Retry export: a failed run keeps `<run>/work`, and the best checkpoint in it can become the
//! model without training again ([`plan_retry`], `train_model.py --export-only`).
//!
//! Where each trainer leaves its best weights ([`best_checkpoint`]; the script's module docs):
//! - Ultralytics: `run/weights/best.pt`, else `last.pt`, written after every epoch;
//! - RF-DETR: `rfdetr-out/checkpoint_best_total.pth` once training ended, else the running best
//!   `checkpoint_best_ema.pth` / `checkpoint_best_regular.pth` beside `training_config.json`;
//! - transformers (RT-DETRv2, D-FINE): `hf-best/`, which the script saves at every new best epoch
//!   (written as `hf-best.tmp`, the previous one set aside as `hf-best.old` before the rename);
//!   when a crash came between those renames, `hf-best.old`, else a complete `hf-best.tmp`
//!   ([`HF_BEST_DIRS`]). Runs of older versions kept nothing on disk: nothing to retry.
//!
//! A run that failed while still training gets the best epoch so far, and the row says so. Resuming
//! the training itself is not offered: Convergence, the selection and the learning-rate bends all
//! live in the trainer's process.
//!
//! Whether a run may be retried is not read from the training folder: [`super::ledger`] decides, when
//! the retry is queued ([`super::service::TrainingService::enqueue_retry`]) and again just before the
//! checkpoint is loaded.
//!
//! The rest is what a run leaves on disk: [`disk_use`] (hard links counted once, on Windows too),
//! [`sizes`] for the rows of the Models and Jobs tabs, [`delete_run_files`] for Remove.

use super::job::{ExportRetry, TrainJob};
use super::service::{RunRecord, RunState};
use super::{Accelerator, Capability, options_with, training_dir};
use crate::config::Config;
use crate::resources::catalog::{Platform, Trainer, format_size};
use crate::resources::export::train::{TrainLane, TrainPaths, train_env_ready};
use anyhow::{Result, anyhow, bail};
use std::path::{Path, PathBuf};

pub(crate) mod sizes;

/// The checkpoint folder of a run.
pub fn work_dir(run_dir: &Path) -> PathBuf {
    run_dir.join("work")
}

/// Disk an export needs beyond the checkpoint it reads: the ONNX twice (work and staging), a
/// comfortable bound for the largest family (RF-DETR L, about 500 MB).
pub const EXPORT_BYTES: u64 = 1 << 30;

/// Where a transformers run's best epoch may be, in order (`save_hf_best` in the script): the
/// saved best; the one before it, set aside while a newer one is renamed in; a newer one written
/// but not renamed in yet. A process that died between those renames leaves only the second and
/// third.
pub const HF_BEST_DIRS: [&str; 3] = ["hf-best", "hf-best.old", "hf-best.tmp"];

/// The best checkpoint `trainer` left in `work` (see the module docs), if any.
pub fn best_checkpoint(trainer: Trainer, work: &Path) -> Option<PathBuf> {
    match trainer {
        Trainer::Ultralytics => {
            let w = work.join("run").join("weights");
            [w.join("best.pt"), w.join("last.pt")]
                .into_iter()
                .find(|p| p.is_file())
        }
        Trainer::RfDetr => {
            let out = work.join("rfdetr-out");
            if !out.join("training_config.json").is_file() {
                return None;
            }
            [
                "checkpoint_best_total.pth",
                "checkpoint_best_ema.pth",
                "checkpoint_best_regular.pth",
            ]
            .into_iter()
            .map(|n| out.join(n))
            .find(|p| p.is_file())
        }
        Trainer::Transformers => HF_BEST_DIRS
            .into_iter()
            .map(|n| work.join(n))
            .find(|d| d.join("model.safetensors").is_file() && d.join("config.json").is_file()),
    }
}

/// Why `r` cannot export again as far as its record and its folder tell, or the checkpoint there.
/// Necessary, never enough: both can be edited, and the ledger decides ([`super::ledger`]). The
/// reasons are for the CLI and the route; the page simply shows no button.
pub fn retry_checkpoint(r: &RunRecord) -> Result<PathBuf, String> {
    if r.state != RunState::Failed {
        return Err(format!(
            "run {} is {}; only a failed run can export again",
            r.id,
            r.describe()
        ));
    }
    if let Some(o) = &r.output {
        return Err(format!(
            "run {} already installed {}: there is nothing to export",
            r.id,
            o.onnx.display()
        ));
    }
    if !r.run_dir.join("data").join("dataset.json").is_file() {
        return Err(format!(
            "run {} has no prepared dataset in {}: it failed before training; queue it again",
            r.id,
            r.run_dir.display()
        ));
    }
    let trainer = r.request.recipe.family.trainer();
    best_checkpoint(trainer, &work_dir(&r.run_dir)).ok_or_else(|| {
        format!(
            "run {} left no checkpoint in {}: it failed before its first validated epoch, its \
             files were removed, or a version that kept none for this family trained it; queue \
             the training again",
            r.id,
            work_dir(&r.run_dir).display()
        )
    })
}

/// S1d: the exporter unpickles the kept checkpoint (Ultralytics loads a `.pt` with
/// `weights_only=False`), so a run whose folders are checked (elevated) admits `<run>/work` whole
/// before the job is queued: a folder the service's account can write is refused, and the export
/// is left to the service or to a run without those rights.
pub fn admit_checkpoint(run_dir: &Path) -> Result<()> {
    use crate::backend::load_guard::{Depth, Use, admit};
    admit(
        Use::Tools,
        "the kept checkpoint (the exporter unpickles it)",
        Some((&work_dir(run_dir), Depth::Tree)),
    )
    .map_err(|e| anyhow!(e))
}

/// The GPU that stands in for the one a run was given and that cannot be used any more (`why`), in
/// whose environment the export then runs: the first whose environment is installed (`ready`), else
/// the automatic pick. The latter is a download of up to several GB the person did not ask for:
/// refused unless `allow_large`, the config's `allow_large_downloads`, since Retry export has no
/// confirmation of its own.
fn stand_in(
    cap: &Capability,
    why: &anyhow::Error,
    allow_large: bool,
    ready: &dyn Fn(TrainLane) -> bool,
) -> Result<Accelerator> {
    let Some(pick) = &cap.accelerator else {
        bail!("{}", cap.summary());
    };
    let mut usable = cap.cuda_options.iter().chain([pick]);
    if let Some(a) = usable.find(|a| ready(a.lane())) {
        return Ok(a.clone());
    }
    if !allow_large {
        bail!(
            "{why}. The export itself needs no GPU, but the training environment for {} has to be \
             downloaded for it (about {}); to allow that, turn on allow_large_downloads (Config \
             page: Allow large downloads), then retry the export",
            pick.choice_label(),
            format_size(pick.lane().estimate().0)
        );
    }
    Ok(pick.clone())
}

/// The job that exports the failed run `r` again: its own name, folder, request and classes.
/// `cap` supplies the environment's PyTorch build. The export itself runs on the CPU, so the GPU the
/// run trained on need not be there any more ([`stand_in`]).
pub fn plan_retry(config: &Config, r: &RunRecord, cap: &Capability) -> Result<TrainJob> {
    // The record is a file of the training folder: its install folder is checked like a typed one.
    if let Some(d) = &r.request.install_dir {
        let d = config.data_path(d);
        crate::config::check_output_folder("install the model in", &d, &config.data_root())?;
    }
    admit_checkpoint(&r.run_dir)?;
    let checkpoint = retry_checkpoint(r).map_err(|e| anyhow!(e))?;
    let paths = TrainPaths::for_config(config);
    let platform = Platform::current();
    let accel = match cap.resolve_gpu(r.request.gpu.as_deref()) {
        Ok(Some(a)) => a,
        Ok(None) => bail!("{}", cap.summary()),
        Err(why) => {
            let a = stand_in(cap, &why, config.allow_large_downloads, &|lane| {
                train_env_ready(&paths, platform, lane)
            })?;
            tracing::info!(
                "retry export of run {}: {why}; it uses the environment of {}",
                r.id,
                a.choice_label()
            );
            a
        }
    };
    if config
        .models
        .iter()
        .any(|m| crate::model::name::same_model_name(&m.effective_name(), &r.name))
    {
        bail!(
            "the config already has a model named {}: remove that model first, or train again \
             under another name",
            r.name
        );
    }
    let t = &config.training;
    let train_seconds = r
        .progress
        .as_ref()
        .and_then(|p| p.history.last().map(|h| h.elapsed_s));
    Ok(TrainJob {
        id: r.id.clone(),
        request: r.request.clone(),
        name: r.name.clone(),
        paths,
        run_dir: r.run_dir.clone(),
        platform,
        accelerator: accel,
        // An export of the kept checkpoint plans no dataset (the run's own data stays), so a list
        // of days held out for good that does not read is no reason to refuse it.
        options: options_with(
            config,
            &r.request,
            super::frozen_heldout(config).unwrap_or_default(),
        ),
        root: config.data_root(),
        timeout: t.timeout(),
        workers: t
            .workers
            .map_or(super::job::Workers::Auto, super::job::Workers::Fixed),
        past_runs: Vec::new(),
        keep_work: false,
        export_only: Some(ExportRetry {
            checkpoint,
            kept: None,
            train_seconds,
            device: r.device.clone(),
        }),
        headroom: crate::training::commit::checked_already,
        reuse_from: Vec::new(),
    })
}

/// What `r` trained until it stopped, for the row beside Retry export. Empty when training ended
/// and only the export failed.
pub fn partial_note(r: &RunRecord) -> String {
    let Some(p) = r.progress.as_ref().filter(|p| p.phase.is_none()) else {
        return if r.progress.is_some() {
            String::new()
        } else {
            "it stopped before reporting an epoch; the export uses the checkpoint it left".into()
        };
    };
    let done = p.history.last().map_or(0, |h| h.epoch);
    match p.best.as_ref() {
        Some(b) => format!(
            "training stopped after epoch {done}: the export uses the best epoch so far ({})",
            b.epoch
        ),
        None => {
            format!("training stopped after epoch {done}: the export uses the best epoch so far")
        }
    }
}

/// Bytes deleting `dir` would free. Each file once, and only files with no link outside `dir`: a
/// dataset's images are hard links to the export they came from, and deleting them frees nothing
/// while the export stays. A file whose identity cannot be read counts in full.
pub fn disk_use(dir: &Path) -> u64 {
    let mut files: Vec<(Option<LinkId>, u64)> = Vec::new();
    files_in(dir, &|_| false, &mut |id, len| files.push((id, len)));
    freed(files)
}

/// Every file under `dir` (links are not followed), as `each(identity, length)`; what `skip` says
/// yes to, a file or a folder with all it holds, is left out, and so is what cannot be read.
pub(crate) fn files_in(
    dir: &Path,
    skip: &dyn Fn(&Path) -> bool,
    each: &mut dyn FnMut(Option<LinkId>, u64),
) {
    read_files(dir, skip, each);
}

/// [`files_in`]; false when something under `dir`, or `dir` itself, could not be read.
fn read_files(
    dir: &Path,
    skip: &dyn Fn(&Path) -> bool,
    each: &mut dyn FnMut(Option<LinkId>, u64),
) -> bool {
    let mut whole = true;
    let mut todo = vec![dir.to_path_buf()];
    while let Some(d) = todo.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            whole = false;
            continue;
        };
        for e in rd {
            let Ok((e, md)) = e.and_then(|e| e.metadata().map(|md| (e, md))) else {
                whole = false;
                continue;
            };
            let path = e.path();
            if skip(&path) {
                continue;
            }
            if md.is_dir() {
                todo.push(path);
            } else if md.is_file() {
                each(link_id(&path, &md), md.len());
            }
        }
    }
    whole
}

/// Where a file's bytes live and how many names they have: (device or volume, file number, links).
/// A hard-link identity, unlike [`super::file_id::FileId`] (size + modification time).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LinkId {
    pub(crate) volume: u64,
    pub(crate) index: u64,
    pub(crate) links: u64,
}

/// What deleting every listed file frees: a file listed under several of its names counts once,
/// and only when all its links are listed (no name outside keeps the bytes). `None` identities
/// count in full.
fn freed(files: impl IntoIterator<Item = (Option<LinkId>, u64)>) -> u64 {
    let mut seen: std::collections::HashMap<(u64, u64), (u64, u64, u64)> =
        std::collections::HashMap::new();
    let mut total = 0u64;
    for (id, len) in files {
        match id {
            Some(id) => {
                let s = seen
                    .entry((id.volume, id.index))
                    .or_insert((0, id.links, len));
                s.0 += 1;
            }
            None => total = total.saturating_add(len),
        }
    }
    for (links_here, links, len) in seen.into_values() {
        if links_here >= links {
            total = total.saturating_add(len);
        }
    }
    total
}

#[cfg(unix)]
pub(crate) fn link_id(_path: &Path, md: &std::fs::Metadata) -> Option<LinkId> {
    use std::os::unix::fs::MetadataExt;
    Some(LinkId {
        volume: md.dev(),
        index: md.ino(),
        links: md.nlink(),
    })
}

/// Windows: the volume serial number, file index and link count of an open handle
/// (`GetFileInformationByHandle` through `winapi-util`). Opened for attributes only, so a file
/// another program holds open is read too.
#[cfg(windows)]
pub(crate) fn link_id(path: &Path, _md: &std::fs::Metadata) -> Option<LinkId> {
    use std::os::windows::fs::OpenOptionsExt;
    /// `FILE_READ_ATTRIBUTES`.
    const READ_ATTRIBUTES: u32 = 0x80;
    let f = std::fs::OpenOptions::new()
        .access_mode(READ_ATTRIBUTES)
        .open(path)
        .ok()?;
    let info = winapi_util::file::information(&f).ok()?;
    Some(LinkId {
        volume: info.volume_serial_number(),
        index: info.file_index(),
        links: info.number_of_links(),
    })
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn link_id(_path: &Path, _md: &std::fs::Metadata) -> Option<LinkId> {
    None
}

/// Whether `run_dir` is the folder of run `id` under the training folder `root`, `<root>/<id>`: a
/// record edited by hand or moved with another training folder names another one.
pub fn is_run_dir(run_dir: &Path, id: &str, root: &Path) -> bool {
    run_dir.parent() == Some(root) && !id.is_empty() && run_dir.file_name().is_some_and(|n| n == id)
}

/// Delete the folder of run `id`, which must be its own ([`is_run_dir`]): nothing else is ever
/// deleted.
pub fn delete_run_files(run_dir: &Path, id: &str, root: &Path) -> Result<()> {
    if !is_run_dir(run_dir, id, root) {
        bail!(
            "{} is not this run's folder under the training folder {}; nothing was deleted, \
             delete it by hand if you no longer need it",
            run_dir.display(),
            root.display()
        );
    }
    let done = crate::resources::manager::remove_any(run_dir);
    // Also after a failure, which may have deleted some. Other runs may share the files.
    sizes::forget();
    done
}

/// [`delete_run_files`] under the training folder of `config`.
pub fn delete_files_of(config: &Config, r: &RunRecord) -> Result<()> {
    delete_run_files(&r.run_dir, &r.id, &training_dir(config))
}

#[cfg(test)]
mod tests;
