//! The disk a run needs against the disk that is free: the needs per folder ([`run_needs`]; frames that
//! cannot be hard-linked count as copies, [`hard_links_work`]), added up per volume ([`combine`]), and
//! the refusal with its next action ([`refusal`], [`check_disk`]).

use super::*;

/// Disk the run's work folder takes, as a multiple of the base weights. Measured on 2-epoch runs:
/// YOLO26n 16 MB of 5.5 MB (best + last), RT-DETRv2 S 77 MB of 81 MB, RF-DETR nano 1.2 GB of 366 MB
/// (the mapped base, `last.ckpt` with the optimizer, the best checkpoints). Two full RF-DETR nano
/// runs kept their work (2026-10-31, `du`): 3.5 GB and 1.6 GB, of which 5 and 1 interval archives
/// of 483 MB (`checkpoint_<epoch>.ckpt`, which the script now turns off: `checkpoint_interval`),
/// so 1.1 GB without them (3.2x: mapped base 350 MB, `last.ckpt` 483 MB, three best checkpoints of
/// 121 MB, `last_ema.pth` 68 MB); 5x leaves room for an rfdetr that refuses the setting (one
/// archive) and for the larger sizes' optimizer state.
pub const WORK_WEIGHT_FACTOR: u64 = 5;
/// Disk per frame beyond its image: the label file, its share of the COCO JSON and the lists.
pub const LABEL_BYTES_PER_FRAME: u64 = 8 * 1024;

/// Disk a run needs on one folder's volume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolumeNeed {
    pub dir: PathBuf,
    pub bytes: u64,
    /// The next action when it does not fit.
    pub advice: &'static str,
}

/// [`VolumeNeed::advice`] of the training folder.
pub const TRAINING_ADVICE: &str = "free some space, or choose a Training folder on a bigger disk \
     (This machine on the Train tab, training.dir in the config)";
/// [`VolumeNeed::advice`] of the folder a model is installed in.
pub const MODELS_ADVICE: &str = "free some space, or install the model in a folder on a bigger disk (Advanced on the Train \
     tab, --install-dir)";
/// [`VolumeNeed::advice`] of the tools folder (environment, base weights).
pub const TOOLS_ADVICE: &str = "free some space, or set download_dir to a bigger disk";

/// The folder of the training folder the hard-link probes of [`copied_bytes`] go in:
/// `<training dir>/runs`, which the storage sweep clears of probes a crash left
/// ([`crate::storage::sweep::LINK_PROBE_PREFIX`]).
pub const LINK_PROBE_DIR: &str = "runs";

/// Whether `file` can be hard-linked into `dir`: the same volume, and a file system that has hard
/// links (exFAT does not, so a same-volume dataset can still be a full copy). Probed with a link
/// (named [`crate::storage::sweep::LINK_PROBE_PREFIX`]) made in `probe_in`, which must be a folder
/// on `dir`'s volume, and removed at once; a folder that refuses the probe says nothing about the
/// volume, so it counts as linkable.
pub(crate) fn hard_links_work(file: &Path, dir: &Path, probe_in: &Path) -> bool {
    if !disk::same_volume(file, dir) {
        return false;
    }
    let probe = probe_path(probe_in);
    match std::fs::hard_link(file, &probe) {
        Ok(()) => {
            remove_probe(&probe);
            true
        }
        Err(e) => e.kind() == std::io::ErrorKind::PermissionDenied,
    }
}

/// A new probe's path in `probe_in`.
pub(super) fn probe_path(probe_in: &Path) -> PathBuf {
    probe_in.join(format!(
        "{}{}",
        crate::storage::sweep::LINK_PROBE_PREFIX,
        uuid::Uuid::new_v4()
    ))
}

/// How long [`remove_probe`] waits before its second try: long enough for a scanner that opened the
/// new link (Windows) to let go, short enough for a page's pre-flight.
const PROBE_RETRY: std::time::Duration = std::time::Duration::from_millis(100);

/// Remove the probe link `probe`, once more after [`PROBE_RETRY`]; one that stays is named in a
/// warning (a second name of a frame, so deleting the frame would not free its bytes) and left to
/// the storage sweep.
fn remove_probe(probe: &Path) {
    let gone = |r: std::io::Result<()>| match r {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    };
    if gone(std::fs::remove_file(probe)).is_ok() {
        return;
    }
    std::thread::sleep(PROBE_RETRY);
    if let Err(e) = gone(std::fs::remove_file(probe)) {
        tracing::warn!(
            "could not remove the hard-link probe {} ({e}), a second name of a frame; the next \
             storage sweep removes it",
            probe.display()
        );
    }
}

/// The folder [`copied_bytes`] probes `run_dir`'s links in: [`LINK_PROBE_DIR`] of its training
/// folder (`run_dir`'s parent: every run folder and the preview's are `<training dir>/<name>`),
/// made when missing, when that folder exists and is on `run_dir`'s volume. Else, as before, the
/// nearest existing ancestor of `run_dir`: a training folder that is not there may be a drive not
/// plugged in, and folders made under its mount point would be on another disk.
pub(super) fn probe_dir(run_dir: &Path) -> Option<PathBuf> {
    let swept = run_dir
        .parent()
        .filter(|t| !t.as_os_str().is_empty() && t.is_dir())
        .map(|t| t.join(LINK_PROBE_DIR))
        .filter(|d| std::fs::create_dir_all(d).is_ok() && disk::same_volume(d, run_dir));
    swept.or_else(|| {
        run_dir
            .ancestors()
            .find(|p| !p.as_os_str().is_empty() && p.is_dir())
            .map(Path::to_path_buf)
    })
}

/// Bytes of the plan's frames that cannot be hard-linked into `run_dir`
/// ([`dataset::write()`] then copies them), each frame once.
pub(super) fn copied_bytes(plan: &Plan, sources: &[Source], run_dir: &Path) -> u64 {
    let frames: BTreeSet<FrameRef> = plan
        .train
        .iter()
        .map(|(r, _)| *r)
        .chain(plan.valid.iter().copied())
        .chain(plan.heldout.iter().copied())
        .collect();
    // Found (and made) at the first probe only.
    let mut probe_in: Option<Option<PathBuf>> = None;
    let mut linked: BTreeMap<usize, bool> = BTreeMap::new();
    let mut bytes = 0u64;
    for r in frames {
        let Some(f) = frame(sources, r) else { continue };
        if *linked.entry(r.0).or_insert_with(|| {
            probe_in
                .get_or_insert_with(|| probe_dir(run_dir))
                .as_deref()
                .is_some_and(|p| hard_links_work(&f.image, run_dir, p))
        }) {
            continue;
        }
        bytes = bytes.saturating_add(std::fs::metadata(&f.image).map_or(0, |m| m.len()));
    }
    bytes
}

/// What one run needs: under its run folder the frames that cannot be linked, their labels, and
/// the work folder ([`WORK_WEIGHT_FACTOR`]; RF-DETR with night augmentation also writes an extra
/// copy of up to every training image); under `models` the ONNX, no larger than the base weights.
pub fn run_needs(
    plan: &Plan,
    sources: &[Source],
    recipe: &TrainRecipe,
    run_dir: &Path,
    models: &Path,
) -> Result<Vec<VolumeNeed>> {
    let weights = recipe.base()?.size();
    let frames = plan.train.len() + plan.valid.len() + plan.heldout.len();
    let mut bytes = copied_bytes(plan, sources, run_dir)
        .saturating_add(frames as u64 * LABEL_BYTES_PER_FRAME)
        .saturating_add(weights.saturating_mul(WORK_WEIGHT_FACTOR));
    let a = &recipe.augment;
    if recipe.family.trainer() == Trainer::RfDetr && (a.dark > 0.0 || a.noise > 0.0 || a.gray > 0.0)
    {
        let images: u64 = plan
            .train
            .iter()
            .filter_map(|(r, _)| frame(sources, *r))
            .map(|f| std::fs::metadata(&f.image).map_or(0, |m| m.len()))
            .sum();
        bytes = bytes.saturating_add(images);
    }
    Ok(vec![
        VolumeNeed {
            dir: run_dir.to_path_buf(),
            bytes,
            advice: TRAINING_ADVICE,
        },
        VolumeNeed {
            dir: models.to_path_buf(),
            bytes: weights,
            advice: MODELS_ADVICE,
        },
    ])
}

/// `needs` per volume, in order, each with the first folder and advice of its volume.
pub fn combine(needs: Vec<VolumeNeed>) -> Vec<VolumeNeed> {
    let mut out: Vec<VolumeNeed> = Vec::new();
    for n in needs.into_iter().filter(|n| n.bytes > 0) {
        match out.iter_mut().find(|o| disk::same_volume(&o.dir, &n.dir)) {
            Some(o) => o.bytes = o.bytes.saturating_add(n.bytes),
            None => out.push(n),
        }
    }
    out
}

/// One volume of the report: what a run needs and what is there.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DiskLine {
    pub dir: PathBuf,
    pub need: u64,
    pub free: Option<u64>,
    /// The free space a run leaves on the volume ([`disk::margin`]).
    pub keep: Option<u64>,
    /// "about 3.1 GB needed under X, 13.2 GB free".
    pub text: String,
}

fn size(b: u64) -> String {
    catalog::format_size(b)
}

/// The [`DiskLine`] of a need, given its volume's space.
pub fn disk_line(n: &VolumeNeed, s: Option<Space>) -> DiskLine {
    DiskLine {
        dir: n.dir.clone(),
        need: n.bytes,
        free: s.map(|s| s.available),
        keep: s.map(|s| s.margin()),
        text: format!(
            "about {} needed under {}, {} free",
            size(n.bytes),
            n.dir.display(),
            s.map_or_else(|| "unknown".to_string(), |s| size(s.available))
        ),
    }
}

/// Why the run does not fit, or None: each need plus the volume's [`disk::margin`] must be free. A
/// volume whose space is unknown never refuses. Pure.
pub fn refusal(needs: &[(VolumeNeed, Option<Space>)]) -> Option<String> {
    let lines: Vec<String> = needs
        .iter()
        .filter_map(|(n, s)| {
            let s = s.filter(|s| n.bytes.saturating_add(s.margin()) > s.available)?;
            Some(format!(
                "Not enough disk space: the run needs about {} under {}, and {} is free (it keeps \
                 {} free so the disk never fills up): {}.",
                size(n.bytes),
                n.dir.display(),
                size(s.available),
                size(s.margin()),
                n.advice
            ))
        })
        .collect();
    (!lines.is_empty()).then(|| lines.join(" "))
}

#[cfg(test)]
thread_local! {
    /// A test that means to look at the real volume. Off, so that a job test's outcome does not
    /// depend on how full the machine's disk is; [`refusal`] is tested on its own.
    pub(crate) static REAL_DISK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`refusal`] on the volumes as they are now.
pub fn check_disk(needs: Vec<VolumeNeed>) -> Result<()> {
    #[cfg(test)]
    if !REAL_DISK.with(std::cell::Cell::get) {
        return Ok(());
    }
    let with_space: Vec<(VolumeNeed, Option<Space>)> = combine(needs)
        .into_iter()
        .map(|n| {
            let s = disk::space(&n.dir);
            (n, s)
        })
        .collect();
    match refusal(&with_space) {
        Some(m) => Err(anyhow!(m)),
        None => Ok(()),
    }
}
