//! What a failed run leaves and says: the scratch deleted from its work folder
//! ([`FAILED_RUN_SCRATCH`]; never a checkpoint a Retry export reads), whether its checkpoints are worth
//! more than a restart ([`keeps_checkpoints`]), and the likely cause with the next action
//! ([`classify_train_failure`], [`explain_full_disk`], [`kept_note`]).

use super::*;

/// What a failed run's `work` folder holds that no Retry export reads (paths under `work`, from
/// `scripts/train_model.py`): RF-DETR's dataset layout with its augmented copies (`rfdetr-data`,
/// rebuilt from `<run>/data` by any new run), the export's scratch (`export`,
/// `rfdetr-export-weights`, both recreated by `--export-only`) and RF-DETR's per-epoch
/// `last.ckpt` (only for resuming the training, which is not offered). Never a checkpoint
/// [`super::super::retry::best_checkpoint`] reads: `hf-best.tmp` stays (a crash between the renames of
/// `save_hf_best` can leave the only whole checkpoint there), as do `training_config.json`,
/// Ultralytics' `run/` and the trainer's logs.
pub const FAILED_RUN_SCRATCH: [&[&str]; 4] = [
    &["rfdetr-data"],
    &["export"],
    &["rfdetr-export-weights"],
    &["rfdetr-out", "last.ckpt"],
];

/// Delete [`FAILED_RUN_SCRATCH`] under the failed run `id`'s `work`, each logged with what it
/// freed ([`crate::storage::size_of`]: hard links into `<run>/data` free nothing). One that cannot
/// be deleted stays for the run's Remove (no sweep touches a run's folder).
pub(super) fn remove_failed_scratch(id: &str, work: &Path) {
    for parts in FAILED_RUN_SCRATCH {
        let p = parts.iter().fold(work.to_path_buf(), |p, n| p.join(n));
        if std::fs::symlink_metadata(&p).is_err() {
            continue;
        }
        let bytes = crate::storage::size_of(&p);
        match manager::remove_any(&p) {
            Ok(()) => tracing::info!(
                run = %id,
                "removed {} ({}): scratch of the failed run that no Retry export reads",
                p.display(),
                catalog::format_size(bytes)
            ),
            Err(e) => tracing::warn!(
                run = %id,
                "could not remove the failed run's scratch {} ({e:#}); another program may hold \
                 a file in it. The run's Remove on the Jobs tab deletes it, or delete it by hand",
                p.display()
            ),
        }
    }
}

/// The failure message's last sentence: the checkpoint that survived and what to do with it.
pub(super) fn kept_note(job: &TrainJob, work: &Path) -> String {
    if super::super::retry::best_checkpoint(job.request.recipe.family.trainer(), work).is_none() {
        return String::new();
    }
    format!(
        ". Its best checkpoint is kept ({} in {}): Retry export on the run's row (train \
         retry-export {}) makes the model without training again",
        catalog::format_size(super::super::retry::disk_use(work)),
        work.display(),
        job.id
    )
}

/// Whether a run out of memory stops rather than restarts from epoch 1: its work folder holds a
/// checkpoint, and either training had ended (a restart would repeat all of it for an export that
/// can be retried alone) or at least [`OOM_RETRY_EPOCHS`] epochs finished. It then fails, keeps the
/// checkpoint, and the row offers its best epoch.
pub(super) fn keeps_checkpoints(
    tp: &TrainProgress,
    trainer: catalog::Trainer,
    work: &Path,
) -> bool {
    (tp.phase.is_some() || tp.history.len() >= OOM_RETRY_EPOCHS)
        && super::super::retry::best_checkpoint(trainer, work).is_some()
}

/// A failure while writing files, as an actionable message: a full disk gets the numbers.
pub(super) fn explain_full_disk(e: anyhow::Error, dir: &Path) -> anyhow::Error {
    if !super::super::import::disk::is_disk_full(&e) {
        return e;
    }
    let free = super::super::import::disk::space(dir)
        .map_or_else(|| "unknown".into(), |s| catalog::format_size(s.available));
    e.context(format!(
        "the disk filled up ({free} free under {}): {}, then train again",
        dir.display(),
        preflight::TRAINING_ADVICE
    ))
}

/// What the failure messages call a training run ([`env::explain_train_failure`]).
pub(super) const TRAINING_TASK: &str = "training";

/// What [`classify_train_failure`] says about the host's memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    /// The run is on Windows (the paging file advice).
    pub windows: bool,
    /// Data loader workers of the last attempt.
    pub workers: u32,
    /// The commit when training started (Windows, automatic workers).
    pub commit: Option<super::super::Commit>,
}

/// The likely cause and next action of a failed training from its last output lines, for the
/// failures the export's classifier does not know (system or GPU memory, an empty or broken
/// dataset).
pub fn classify_train_failure(
    lines: &[String],
    recipe: &TrainRecipe,
    host: &HostMemory,
) -> Option<String> {
    let has = |pats: &[&str]| {
        lines
            .iter()
            .rev()
            .find(|l| pats.iter().any(|p| l.contains(p)))
    };
    if let Some(l) = host_out_of_memory_line(lines) {
        let who = if host.workers == 0 {
            "the training process alone needed more than was free (no data loader workers)"
                .to_string()
        } else {
            format!(
                "each of the {} loads PyTorch (~1 GB each)",
                super::super::workers_text(host.workers)
            )
        };
        let commit = host
            .commit
            .map(|c| {
                format!(
                    "; commit {:.1} of {:.1} GB was in use when training started",
                    super::super::gib(c.in_use()),
                    super::super::gib(c.limit)
                )
            })
            .unwrap_or_default();
        let fix = if host.windows {
            "Let Windows manage the paging file size (System Properties > Advanced > \
             Performance > Virtual memory) or close other programs"
        } else {
            "Close other programs or add swap"
        };
        let force = if host.workers > 0 {
            " (or set training.workers to 0 in the config)"
        } else {
            ""
        };
        return Some(format!(
            "training ran out of system memory ({}): {who}{commit}. {fix}{force}, then train \
             again",
            l.trim()
        ));
    }
    if let Some(l) = out_of_memory_line(lines) {
        return Some(format!(
            "the GPU ran out of memory ({}): train again with a smaller batch (now {}) or input \
             size (now {}), or a smaller model size; close other programs that use the GPU",
            l.trim(),
            recipe.batch,
            recipe.imgsz
        ));
    }
    if let Some(l) = has(&[
        "no kernel image is available",
        "CUDA error: invalid device function",
    ]) {
        return Some(format!(
            "the PyTorch build has no kernels for this GPU ({}); see the Train tab's \
             capability notes",
            l.trim()
        ));
    }
    if let Some(l) = has(&[
        "Dataset images not found",
        "No labels found",
        "No images found",
    ]) {
        return Some(format!(
            "the trainer found no usable images ({}); check the export folder",
            l.trim()
        ));
    }
    None
}
