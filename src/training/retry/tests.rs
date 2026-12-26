//! Tests of the retry of a failed run's export ([`super`]): which checkpoint is best, which runs
//! may retry, the disk counts and the deletion of a run's files.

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
    let script = include_str!("../../../scripts/train_model.py");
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

/// The export runs on the CPU: a run whose GPU was taken out or is numbered another way now is
/// exported all the same, with an environment that is installed, else the automatic pick's, and the
/// record keeps the GPU it trained on. An environment that is not there is downloaded only with
/// `allow_large_downloads`, as for a training. Without any GPU the export is refused.
#[test]
fn a_retry_does_not_need_the_gpu_the_run_trained_on() {
    use crate::backend::detect::{
        ComputeCapability, CudaInfo, GpuAdapter, GpuVendor, HardwareInfo,
    };
    let root = crate::test_dirs::TempDir::new("retry-gpu-gone");
    let run = root.join("training/r1");
    put(&run.join("data/dataset.json"), 2);
    put(&run.join("work/run/weights/best.pt"), 2);
    let config = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let allowed = Config {
        allow_large_downloads: true,
        ..config.clone()
    };
    let mut r = record(&run, RunState::Failed);
    r.request.gpu = Some("cuda:1".into());
    let card = |name: &str, cc: (u32, u32)| GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb: 12288,
        index: 0,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal: 0,
            compute_capability: ComputeCapability::new(cc.0, cc.1),
        }),
    };
    let machine = |gpus: Vec<GpuAdapter>| {
        let hw = HardwareInfo::new("linux", "x86_64", gpus).with_cuda_driver(13, 0);
        crate::training::capability::capability(&hw, None)
    };
    let plan = |config: &Config, gpus: Vec<GpuAdapter>| {
        plan_retry(config, &r, &machine(gpus)).map_err(|e| format!("{e:#}"))
    };
    let left = || vec![card("RTX 3060", (8, 6))];
    // No environment is installed under this root.
    let e = plan(&config, left()).err().unwrap();
    let size = format_size(TrainLane::Cu126.estimate().0);
    for part in [
        "cuda:1: no such CUDA device",
        "environment for RTX 3060 (cuda:0",
        size.as_str(),
        "allow_large_downloads",
    ] {
        assert!(e.contains(part), "{part}: {e}");
    }
    let job = plan(&allowed, left()).unwrap();
    assert_eq!(job.accelerator.device_arg(), "cuda:0");
    assert_eq!(job.request.gpu.as_deref(), Some("cuda:1"));
    assert_eq!(job.export_only.unwrap().device, r.device);
    for config in [&config, &allowed] {
        let e = plan(config, Vec::new()).err().unwrap();
        assert!(e.contains("training is not available"), "{e}");
    }
    // An installed environment needs no download, but it has to be the one of the card that is left.
    let why = anyhow!("gone");
    for (gpu, lane, other) in [
        (card("RTX 3060", (8, 6)), TrainLane::Cu126, TrainLane::Cu130),
        (
            card("RTX 5070", (12, 0)),
            TrainLane::Cu130,
            TrainLane::Cu126,
        ),
    ] {
        let cap = machine(vec![gpu]);
        let picked = stand_in(&cap, &why, false, &|l| l == lane).unwrap();
        assert_eq!(picked.lane(), lane);
        assert!(stand_in(&cap, &why, false, &|l| l == other).is_err());
    }
    // With two cards left, one whose environment is installed goes before the automatic pick.
    let mut second = card("RTX 3060", (8, 6));
    second.index = 1;
    second.cuda.as_mut().unwrap().ordinal = 1;
    let cap = machine(vec![card("RTX 5070", (12, 0)), second]);
    assert_eq!(cap.accelerator.as_ref().unwrap().device_arg(), "cuda:0");
    for allow in [false, true] {
        let only_cu126 = stand_in(&cap, &why, allow, &|l| l == TrainLane::Cu126).unwrap();
        assert_eq!(only_cu126.device_arg(), "cuda:1");
        let both = stand_in(&cap, &why, allow, &|_| true).unwrap();
        assert_eq!(both.device_arg(), "cuda:0");
    }
    let neither = stand_in(&cap, &why, true, &|_| false).unwrap();
    assert_eq!(neither.device_arg(), "cuda:0");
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
