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
use super::{Capability, options_with, training_dir};
use crate::config::Config;
use crate::resources::catalog::{Platform, Trainer};
use crate::resources::export::train::TrainPaths;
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

/// The job that exports the failed run `r` again: its own name, folder, request and classes.
/// `cap` supplies the environment's PyTorch build (the export itself runs on the CPU).
pub fn plan_retry(config: &Config, r: &RunRecord, cap: &Capability) -> Result<TrainJob> {
    // The record is a file of the training folder: its install folder is checked like a typed one.
    if let Some(d) = &r.request.install_dir {
        let d = config.data_path(d);
        crate::config::check_output_folder("install the model in", &d, &config.data_root())?;
    }
    admit_checkpoint(&r.run_dir)?;
    let checkpoint = retry_checkpoint(r).map_err(|e| anyhow!(e))?;
    let cap = &cap.for_gpu(r.request.gpu.as_deref())?;
    let Some(accel) = cap.accelerator.clone() else {
        bail!("{}", cap.summary());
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
        paths: TrainPaths::for_config(config),
        run_dir: r.run_dir.clone(),
        platform: Platform::current(),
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
mod tests {
    use super::*;
    use crate::resources::catalog::TrainFamily;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bop-retry-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn put(p: &Path, n: usize) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![1u8; n]).unwrap();
    }

    #[test]
    fn each_trainer_has_its_best_checkpoint() {
        let w = tmp("ckpt");
        assert_eq!(best_checkpoint(Trainer::Ultralytics, &w), None);
        put(&w.join("run/weights/last.pt"), 1);
        assert_eq!(
            best_checkpoint(Trainer::Ultralytics, &w),
            Some(w.join("run/weights/last.pt"))
        );
        put(&w.join("run/weights/best.pt"), 1);
        assert_eq!(
            best_checkpoint(Trainer::Ultralytics, &w),
            Some(w.join("run/weights/best.pt"))
        );
        // RF-DETR: the finished best, else the running one; none without its config.
        put(&w.join("rfdetr-out/checkpoint_best_ema.pth"), 1);
        assert_eq!(best_checkpoint(Trainer::RfDetr, &w), None);
        put(&w.join("rfdetr-out/training_config.json"), 1);
        assert_eq!(
            best_checkpoint(Trainer::RfDetr, &w),
            Some(w.join("rfdetr-out/checkpoint_best_ema.pth"))
        );
        put(&w.join("rfdetr-out/checkpoint_best_total.pth"), 1);
        assert_eq!(
            best_checkpoint(Trainer::RfDetr, &w),
            Some(w.join("rfdetr-out/checkpoint_best_total.pth"))
        );
        // transformers: the whole folder, or nothing.
        put(&w.join("hf-best/config.json"), 1);
        assert_eq!(best_checkpoint(Trainer::Transformers, &w), None);
        put(&w.join("hf-best/model.safetensors"), 1);
        assert_eq!(
            best_checkpoint(Trainer::Transformers, &w),
            Some(w.join("hf-best"))
        );
        let _ = std::fs::remove_dir_all(&w);
    }

    /// A whole `save_pretrained` checkpoint holding `tag`.
    fn hf(dir: &Path, tag: &str) {
        put(&dir.join("model.safetensors"), 1);
        std::fs::write(dir.join("config.json"), tag).unwrap();
    }

    /// The tag of the checkpoint the Retry export would read in `work`.
    fn retried(work: &Path) -> Option<String> {
        best_checkpoint(Trainer::Transformers, work)
            .map(|d| std::fs::read_to_string(d.join("config.json")).unwrap())
    }

    /// A transformers run killed between `save_hf_best`'s renames leaves its best epoch as
    /// `hf-best.old` (the previous best, set aside) or `hf-best.tmp` (the new one, not renamed in):
    /// the Retry export takes `hf-best`, then `hf-best.old`, then `hf-best.tmp`, each only whole.
    #[test]
    fn a_transformers_checkpoint_caught_between_renames_is_still_found() {
        let w = tmp("hf-fallback");
        put(&w.join("hf-best.tmp/config.json"), 1);
        assert_eq!(retried(&w), None, "a partial save is no checkpoint");
        hf(&w.join("hf-best.tmp"), "new");
        assert_eq!(retried(&w).as_deref(), Some("new"));
        hf(&w.join("hf-best.old"), "previous");
        assert_eq!(retried(&w).as_deref(), Some("previous"));
        put(&w.join("hf-best/config.json"), 1);
        assert_eq!(
            retried(&w).as_deref(),
            Some("previous"),
            "hf-best is not whole"
        );
        hf(&w.join("hf-best"), "best");
        assert_eq!(retried(&w).as_deref(), Some("best"));
        let _ = std::fs::remove_dir_all(&w);
    }

    /// The script's `save_hf_best` (skipped without Python 3), killed at each point between its
    /// steps (a `BaseException` the function does not catch, as `os._exit` or a kill): the work
    /// folder always holds a whole checkpoint the Retry export finds, and the next save cleans up
    /// what the killed one left. A failed save keeps the previous best.
    #[test]
    fn save_hf_best_leaves_a_whole_checkpoint_wherever_it_is_killed() {
        let script = include_str!("../../scripts/train_model.py");
        let root = tmp("hf-save");
        let code = format!(
            r#"
import json, pathlib, shutil, sys
ns = {{"__name__": "train_model"}}
exec(compile(sys.stdin.read(), "train_model.py", "exec"), ns)
root = pathlib.Path({root})

class Killed(BaseException):
    pass

class Model:
    def __init__(self, tag, fail=False):
        self.tag, self.fail = tag, fail
    def save_pretrained(self, d):
        d = pathlib.Path(d)
        d.mkdir(parents=True)
        (d / "config.json").write_text(self.tag)
        if self.fail:
            raise OSError(28, "No space left on device")
        (d / "model.safetensors").write_bytes(b"w")

real_replace, real_rmtree = pathlib.Path.replace, shutil.rmtree
def kill_on(when):
    def replace(self, target):
        if when == ("replace", pathlib.Path(target).name):
            raise Killed()
        return real_replace(self, target)
    def rmtree(p, *a, **k):
        if when == ("rmtree", pathlib.Path(p).name):
            raise Killed()
        return real_rmtree(p, *a, **k)
    pathlib.Path.replace, shutil.rmtree = replace, rmtree

def state(w):
    out = {{}}
    for n in ("hf-best", "hf-best.old", "hf-best.tmp"):
        c = w / n / "config.json"
        out[n] = c.read_text() if c.is_file() and (w / n / "model.safetensors").is_file() else None
    return out

out = {{}}
for name, when in [("aside", ("replace", "hf-best.old")), ("in", ("replace", "hf-best")),
                   ("cleanup", ("rmtree", "hf-best.old")), ("none", None)]:
    w = root / name
    w.mkdir()
    ns["save_hf_best"](Model("e1"), w)
    kill_on(when)
    try:
        ns["save_hf_best"](Model("e2"), w)
    except Killed:
        pass
    finally:
        pathlib.Path.replace, shutil.rmtree = real_replace, real_rmtree
    out[name] = state(w)
    shutil.copytree(w, root / (name + "-killed"))
    ns["save_hf_best"](Model("e3"), w)
    out[name + "-next"] = state(w)
w = root / "full"
w.mkdir()
ns["save_hf_best"](Model("e1"), w)
ns["save_hf_best"](Model("e2", fail=True), w)
out["full"] = state(w)
print("RESULT: " + json.dumps(out))
"#,
            root = serde_json::to_string(&root.to_string_lossy()).unwrap()
        );
        let Some(python) = crate::training::progress::test_python::python3("save_hf_best") else {
            let _ = std::fs::remove_dir_all(&root);
            return;
        };
        let out = crate::training::progress::test_python::run(python, &["-I", "-c", &code], script);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let line = stdout
            .lines()
            .find_map(|l| l.strip_prefix("RESULT: "))
            .unwrap_or_else(|| {
                panic!(
                    "no result in {stdout} {}",
                    String::from_utf8_lossy(&out.stderr)
                )
            });
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let st = |best: Option<&str>, old: Option<&str>, tmp: Option<&str>| serde_json::json!({"hf-best": best, "hf-best.old": old, "hf-best.tmp": tmp});
        // Killed before setting the best aside: the previous best stays in place.
        assert_eq!(v["aside"], st(Some("e1"), None, Some("e2")));
        // Between the renames: no `hf-best`, the previous best aside, the new one beside it.
        assert_eq!(v["in"], st(None, Some("e1"), Some("e2")));
        // After both, before the old one went: the new best in place.
        assert_eq!(v["cleanup"], st(Some("e2"), Some("e1"), None));
        assert_eq!(v["none"], st(Some("e2"), None, None));
        // The next save ends with the one checkpoint, whatever the killed one left.
        for k in ["aside", "in", "cleanup", "none"] {
            assert_eq!(v[format!("{k}-next")], st(Some("e3"), None, None), "{k}");
        }
        // A failed save (a full disk) keeps the previous best.
        assert_eq!(v["full"], st(Some("e1"), None, None));
        // And the Retry export reads a whole checkpoint from what each kill left (copied aside).
        let expect = [
            ("aside-killed", "e1"),
            ("in-killed", "e1"),
            ("cleanup-killed", "e2"),
            ("full", "e1"),
        ];
        for (k, tag) in expect {
            assert_eq!(retried(&root.join(k)).as_deref(), Some(tag), "{k}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    fn record(run_dir: &Path, state: RunState) -> RunRecord {
        let recipe = crate::training::TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
        serde_json::from_value(serde_json::json!({
            "id": "r1", "name": "my-model", "created": "",
            "request": {"recipe": recipe, "datasets": []},
            "device": "mps", "state": state, "stage": "train", "step": 5, "steps": 8, "percent": 40,
            "detail": "", "run_dir": run_dir
        }))
        .unwrap()
    }

    #[test]
    fn only_a_failed_run_with_a_dataset_and_a_checkpoint_retries() {
        let d = tmp("eligible");
        let r = record(&d, RunState::Failed);
        assert!(
            retry_checkpoint(&r)
                .unwrap_err()
                .contains("no prepared dataset")
        );
        put(&d.join("data/dataset.json"), 2);
        assert!(
            retry_checkpoint(&r)
                .unwrap_err()
                .contains("left no checkpoint")
        );
        put(&d.join("work/run/weights/best.pt"), 2);
        assert_eq!(
            retry_checkpoint(&r).unwrap(),
            d.join("work/run/weights/best.pt")
        );
        assert!(retry_checkpoint(&record(&d, RunState::Cancelled)).is_err());
        assert!(retry_checkpoint(&record(&d, RunState::Running)).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The record's install folder is checked again: the record is a file in the training folder.
    #[test]
    fn retry_into_a_protected_folder_is_refused() {
        let root = crate::test_dirs::TempDir::new("retry-protected");
        std::fs::create_dir_all(root.join("tools/x")).unwrap();
        crate::test_dirs::link_dir(&root.join("tools"), &root.join("link"));
        let run = root.join("training/r1");
        put(&run.join("data/dataset.json"), 2);
        put(&run.join("work/run/weights/best.pt"), 2);
        let config = Config {
            download_dir: Some(root.to_path_buf()),
            ..Default::default()
        };
        let cap = crate::training::capability::capability(
            &crate::backend::detect::HardwareInfo::new(
                "macos",
                "aarch64",
                vec![crate::backend::detect::apple_gpu("Apple M1")],
            ),
            Some(16.0),
        );
        let plan = |dir: Option<PathBuf>| {
            let mut r = record(&run, RunState::Failed);
            r.request.install_dir = dir;
            plan_retry(&config, &r, &cap).map_err(|e| format!("{e:#}"))
        };
        for bad in ["tools", "tools/x", "tools/new", "link/x", "openvino"] {
            let e = plan(Some(root.join(bad))).err().unwrap();
            assert!(e.contains("the programs it runs"), "{bad}: {e}");
        }
        for ok in [None, Some(root.join("mine")), root.parent().map(Into::into)] {
            plan(ok).unwrap();
        }
    }

    /// An export of the kept checkpoint plans no dataset: it needs neither the dataset's drive nor
    /// its list of camera days held out for good, without which no new run starts.
    #[test]
    fn a_retry_needs_no_dataset_drive() {
        let root = crate::test_dirs::TempDir::new("retry-drive-gone");
        let run = root.join("training/r1");
        put(&run.join("data/dataset.json"), 2);
        put(&run.join("work/run/weights/best.pt"), 2);
        let mut config = Config {
            download_dir: Some(root.to_path_buf()),
            ..Default::default()
        };
        config.collect.dir = Some(root.join("drive/frames"));
        let cap = crate::training::capability::capability(
            &crate::backend::detect::HardwareInfo::new(
                "macos",
                "aarch64",
                vec![crate::backend::detect::apple_gpu("Apple M1")],
            ),
            Some(16.0),
        );
        crate::training::frozen_heldout(&config).unwrap_err();
        let job = plan_retry(&config, &record(&run, RunState::Failed), &cap).unwrap();
        assert!(job.export_only.is_some() && job.options.frozen_heldout.is_empty());
        assert!(!root.join("drive").exists());
    }

    #[test]
    fn the_partial_note_says_when_training_did_not_end() {
        let d = tmp("note");
        let mut r = record(&d, RunState::Failed);
        assert!(partial_note(&r).contains("before reporting"));
        r.progress = serde_json::from_value(serde_json::json!({
            "phase": "export"
        }))
        .ok();
        assert_eq!(partial_note(&r), "");
        r.progress = serde_json::from_value(serde_json::json!({
            "history": [{"epoch": 7, "elapsed_s": 1.0, "metrics": {}}]
        }))
        .ok();
        assert!(
            partial_note(&r).contains("after epoch 7"),
            "{}",
            partial_note(&r)
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn freed_counts_a_linked_file_once_and_only_with_all_its_links() {
        let id = |index, links| {
            Some(LinkId {
                volume: 7,
                index,
                links,
            })
        };
        // Two names of one file, both listed: once. One of two names: nothing freed. A file of
        // another volume with the same index is another file. Unknown identity: in full.
        let files = [
            (id(1, 2), 1000),
            (id(1, 2), 1000),
            (id(2, 2), 300),
            (id(3, 1), 500),
            (
                Some(LinkId {
                    volume: 8,
                    index: 1,
                    links: 1,
                }),
                40,
            ),
            (None, 6),
        ];
        assert_eq!(freed(files), 1000 + 500 + 40 + 6);
        assert_eq!(freed([]), 0);
    }

    #[test]
    fn disk_use_counts_what_deleting_frees() {
        let d = tmp("disk");
        put(&d.join("run/a.bin"), 1000);
        put(&d.join("run/sub/b.bin"), 500);
        // Two links inside: one file. A link outside: nothing freed.
        std::fs::hard_link(d.join("run/a.bin"), d.join("run/sub/a-link.bin")).unwrap();
        put(&d.join("export/c.jpg"), 300);
        std::fs::hard_link(d.join("export/c.jpg"), d.join("run/sub/c.jpg")).unwrap();
        // On every OS (Windows counted a.bin twice and c.jpg in full before).
        assert_eq!(disk_use(&d.join("run")), 1500);
        assert_eq!(disk_use(&d.join("missing")), 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn delete_run_files_only_touches_the_runs_own_folder() {
        let root = tmp("delete");
        let run = root.join("r1");
        put(&run.join("work/x"), 1);
        put(&root.join("runs.json"), 1);
        // Another run's name, the root itself, a folder elsewhere: refused, nothing gone.
        assert!(delete_run_files(&run, "r2", &root).is_err());
        assert!(delete_run_files(&root, "training", &root).is_err());
        assert!(delete_run_files(&run, "", &root).is_err());
        assert!(delete_run_files(&run, "r1", &root.join("other")).is_err());
        assert!(run.join("work/x").is_file());
        delete_run_files(&run, "r1", &root).unwrap();
        assert!(!run.exists());
        assert!(root.join("runs.json").is_file());
        let _ = std::fs::remove_dir_all(&root);
    }
}
