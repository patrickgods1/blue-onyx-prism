//! Tests of the training stage machine and the queue over fakes (no network, no Python): the
//! export's [`Fake`] for uv / downloads, plus a fake `train_model.py` that prints `@train`
//! events and writes the exported files.

use super::*;
use crate::backend::detect::ComputeCapability;
use crate::resources::export::fake::{Fake, arg_after};
use crate::resources::export::train::TrainLane;
use crate::resources::export::{ChildFailed, Cmd};
use crate::training::ledger::{Checkpoint, Ledger};
use crate::training::service::{self, RunState, TrainingService};
use std::sync::{Arc, Mutex};

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("bop-train-job-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

/// What the fake training script does.
#[derive(Default)]
struct TrainFake {
    inner: Fake,
    cuda: bool,
    mps: bool,
    /// Block in training until cancelled.
    hang: bool,
    /// While it blocks: fail once the run's `work` is gone, as a trainer whose drive goes does.
    needs_work: bool,
    /// And write a checkpoint again before it fails, at the same path: in the drive's place.
    makes_work_again: bool,
    /// Fail the training with these output lines.
    fail_lines: Vec<&'static str>,
    /// Report these classes instead of the dataset's.
    wrong_classes: Option<Vec<String>>,
    /// Report this service family instead of the recipe's.
    wrong_family: Option<&'static str>,
    /// Finish without the `done` report.
    no_done_report: bool,
    /// Run out of GPU memory when `--batch` is above this, after `oom_epochs` finished epochs.
    oom_above: Option<u32>,
    oom_epochs: u32,
    /// Write the stop file (the user's Finish now) just before running out of GPU memory.
    finish_before_oom: bool,
    /// Whether the stop file existed when each training command started (not the self-check).
    stop_at_start: Mutex<Vec<bool>>,
    /// Run out of system memory (the incident's lines) when `--workers` is above this.
    host_oom_above: Option<u32>,
    /// Write `<work>/run/weights/best.pt`, as Ultralytics does after an epoch.
    checkpoint: bool,
    /// Fail with these lines once training ended, in the export, unless `--export-only`.
    export_fails: Vec<&'static str>,
    /// Fail like that with `--export-only` too.
    retry_fails: bool,
    /// Leave what RF-DETR leaves in `<work>` (its dataset layout, `last.ckpt`, a running best,
    /// the export's scratch), plus a transformers `hf-best.tmp`, before anything else happens.
    rfdetr_files: bool,
    /// Print this many plain lines while training.
    extra_lines: usize,
    train_cmds: Mutex<Vec<Cmd>>,
}

/// What [`TrainFake::rfdetr_files`] writes under `<work>` (path, bytes).
const RFDETR_FILES: [(&str, usize); 10] = [
    ("rfdetr-data/train/_annotations.coco.json", 64),
    ("rfdetr-data/train/aug-0001.jpg", 4096),
    ("rfdetr-out/last.ckpt", 8192),
    ("rfdetr-out/training_config.json", 32),
    ("rfdetr-out/checkpoint_best_ema.pth", 2048),
    ("rfdetr-out/log.txt", 16),
    ("rfdetr-export-weights/checkpoint_best_total.pth", 2048),
    ("export/night.onnx", 1024),
    ("hf-best.tmp/model.safetensors", 512),
    ("hf-best.tmp/config.json", 8),
];

impl TrainFake {
    fn new() -> Self {
        Self {
            inner: Fake::new(),
            mps: true,
            ..Default::default()
        }
    }
}

impl CommandRunner for TrainFake {
    fn run(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
        let d = cmd.display();
        if !d.contains("train_model.py") {
            return self.inner.run(cmd, on_line, cancel);
        }
        self.train_cmds.lock().unwrap().push(cmd.clone());
        if d.contains("--self-check") {
            on_line("[train_model] self-check: importing torch");
            on_line(&format!(
                "@train {{\"event\":\"self_check\",\"cuda\":{},\"mps\":{},\"cuda_ok\":true,\"torch\":\"2.14.0\"}}",
                self.cuda, self.mps
            ));
            return Ok(());
        }
        if self.checkpoint {
            let w = arg_after(cmd, "--work")
                .unwrap()
                .join("run")
                .join("weights");
            std::fs::create_dir_all(&w).unwrap();
            std::fs::write(w.join("best.pt"), vec![7u8; 2048]).unwrap();
        }
        if let Some(stop) = arg_after(cmd, "--stop-file") {
            self.stop_at_start.lock().unwrap().push(stop.exists());
        }
        let export_only = arg_after(cmd, "--export-only").is_some();
        if self.rfdetr_files && !export_only {
            let w = arg_after(cmd, "--work").unwrap();
            for (f, n) in RFDETR_FILES {
                let p = w.join(f);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(&p, vec![3u8; n]).unwrap();
            }
        }
        for i in 0..self.extra_lines {
            on_line(&format!("trainer line {i}"));
        }
        if export_only {
            if self.hang && !self.needs_work {
                while !cancel.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                return Err(anyhow!(Cancelled));
            }
            on_line(r#"@train {"event":"phase","phase":"export","detail":"exporting best.pt"}"#);
            if self.retry_fails {
                return Err(anyhow::Error::new(ChildFailed {
                    program: "python".into(),
                    status: "exit status: 1".into(),
                    lines: vec!["RuntimeError: the export failed again".to_string()],
                }));
            }
        } else {
            on_line(
                r#"@train {"event":"start","device":"mps","train_images":20,"valid_images":2,"epochs":2}"#,
            );
        }
        if self.hang && !export_only {
            // Like the script: an epoch, then waiting; the stop file (Finish now) ends training.
            on_line(r#"@train {"event":"epoch","epoch":1,"epochs":2,"loss":2.0,"map":0.3}"#);
            let stop = arg_after(cmd, "--stop-file").unwrap();
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err(anyhow!(Cancelled));
                }
                if stop.exists() {
                    on_line(
                        r#"@train {"event":"stop","reason":"finish","epoch":1,"best_epoch":1,"best":0.3}"#,
                    );
                    break;
                }
                let work = arg_after(cmd, "--work").unwrap();
                if self.needs_work && !work.exists() {
                    if self.makes_work_again {
                        std::fs::create_dir_all(work.join("run/weights")).unwrap();
                        std::fs::write(work.join("run/weights/best.pt"), b"another").unwrap();
                    }
                    return Err(anyhow::Error::new(ChildFailed {
                        program: "python".into(),
                        status: "exit status: 1".into(),
                        lines: vec!["FileNotFoundError: last.pt".to_string()],
                    }));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let batch: u32 = arg_after(cmd, "--batch")
            .and_then(|b| b.to_str().and_then(|b| b.parse().ok()))
            .unwrap_or(0);
        let workers: u32 = arg_after(cmd, "--workers")
            .and_then(|w| w.to_str().and_then(|w| w.parse().ok()))
            .unwrap_or(0);
        if self.host_oom_above.is_some_and(|max| workers > max) {
            let lines: Vec<String> = HOST_OOM.lines().map(str::to_string).collect();
            for l in &lines {
                on_line(l);
            }
            return Err(anyhow::Error::new(ChildFailed {
                program: "python".into(),
                status: "exit code: 1".into(),
                lines,
            }));
        }
        if self.oom_above.is_some_and(|max| batch > max) {
            if self.finish_before_oom {
                let stop = arg_after(cmd, "--stop-file").unwrap();
                std::fs::create_dir_all(stop.parent().unwrap()).unwrap();
                std::fs::write(&stop, "finish").unwrap();
            }
            for e in 1..=self.oom_epochs {
                on_line(&format!(
                    "@train {{\"event\":\"epoch\",\"epoch\":{e},\"epochs\":9,\"loss\":1.0}}"
                ));
            }
            let lines = vec![
                "Traceback (most recent call last):".to_string(),
                "RuntimeError: MPS backend out of memory (MPS allocated: 11.00 GiB)".to_string(),
            ];
            for l in &lines {
                on_line(l);
            }
            return Err(anyhow::Error::new(ChildFailed {
                program: "python".into(),
                status: "exit status: 1".into(),
                lines,
            }));
        }
        if !self.fail_lines.is_empty() {
            for l in &self.fail_lines {
                on_line(l);
            }
            return Err(anyhow::Error::new(ChildFailed {
                program: "python".into(),
                status: "exit status: 1".into(),
                lines: self.fail_lines.iter().map(|l| l.to_string()).collect(),
            }));
        }
        if !export_only {
            for e in 1..=2 {
                on_line(&format!(
                    "noise @train {{\"event\":\"batch\",\"epoch\":{e},\"epochs\":2,\"batch\":1,\"batches\":2}}"
                ));
                on_line(&format!(
                    "@train {{\"event\":\"epoch\",\"epoch\":{e},\"epochs\":2,\"loss\":{}}}",
                    3.0 - f64::from(e)
                ));
            }
            on_line(r#"@train {"event":"phase","phase":"export","detail":"x"}"#);
            if !self.export_fails.is_empty() {
                for l in &self.export_fails {
                    on_line(l);
                }
                return Err(anyhow::Error::new(ChildFailed {
                    program: "python".into(),
                    status: "exit status: 1".into(),
                    lines: self.export_fails.iter().map(|l| l.to_string()).collect(),
                }));
            }
        }
        let name = arg_after(cmd, "--name").unwrap().display().to_string();
        let out = arg_after(cmd, "--out-dir").unwrap();
        let data = arg_after(cmd, "--data").unwrap();
        let classes: Vec<String> = self.wrong_classes.clone().unwrap_or_else(|| {
            std::fs::read_to_string(data.join("classes.txt"))
                .unwrap()
                .lines()
                .map(str::to_string)
                .collect()
        });
        let family = match arg_after(cmd, "--family").unwrap().to_str().unwrap() {
            _ if self.wrong_family.is_some() => self.wrong_family.unwrap(),
            "yolo26" => "yolo26",
            "yolo11" | "yolov8" => "yolo8",
            "rfdetr" => "rfdetr",
            _ => "detr",
        };
        std::fs::write(out.join(format!("{name}.onnx")), vec![1u8; 4096]).unwrap();
        let names: String = classes.iter().map(|c| format!("  - {c}\n")).collect();
        std::fs::write(out.join(format!("{name}.yaml")), format!("NAMES:\n{names}")).unwrap();
        if self.no_done_report {
            return Ok(());
        }
        on_line(&format!(
            "@train {}",
            serde_json::json!({"event": "done", "onnx": out.join(format!("{name}.onnx")), "yaml": "y",
                "family": family, "classes": classes, "imgsz": 640, "seconds": 12.5, "device": "mps"})
        ));
        Ok(())
    }
}

impl Fetcher for TrainFake {
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.inner.fetch(res, dir, progress, cancel)
    }
}

/// Records the hook calls; the benchmark answers `bench`.
#[derive(Default)]
struct RecHooks {
    registered: Mutex<Vec<TrainOutput>>,
    benched: Mutex<Vec<(Option<PathBuf>, Vec<String>)>>,
    bench_fails: bool,
    baseline_fails: bool,
}

impl Hooks for RecHooks {
    fn register(&self, out: &TrainOutput) -> Result<String> {
        self.registered.lock().unwrap().push(out.clone());
        Ok(format!("added {}", out.name))
    }
    fn benchmark(
        &self,
        out: &TrainOutput,
        extra: &[String],
        _: &[String],
        _: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        self.benched
            .lock()
            .unwrap()
            .push((out.heldout.clone(), extra.to_vec()));
        if self.bench_fails {
            bail!("no runtime");
        }
        Ok(Some(BenchSummary {
            ap50: Some(0.61),
            ms_p50: Some(12.0),
            ..BenchSummary::default()
        }))
    }
    fn baseline(
        &self,
        _: &TrainOutput,
        extra: &[String],
        _: &[String],
        run_dir: &Path,
        _: &AtomicBool,
    ) -> Result<Option<Baseline>> {
        if self.baseline_fails {
            bail!("no runtime for the default");
        }
        assert!(run_dir.is_dir());
        // With recall cells, which the run does not keep for a baseline.
        let mut cells = super::RecallCells::default();
        cells.by_scene.insert(
            "all".into(),
            vec![crate::benchmark::ClassRecall::new("cat", 3, 1)],
        );
        Ok(Some(Baseline {
            model: format!("default+{}", extra.len()),
            summary: Some(BenchSummary {
                recall_cells: cells,
                ..BenchSummary::default()
            }),
            ..Baseline::default()
        }))
    }
}

fn jpg(path: &Path) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::RgbImage::from_pixel(40, 30, image::Rgb([50, 60, 70]))
        .save(path)
        .unwrap();
}

/// A review export: 2 cameras x 2 days, cat / raccoon boxes and empty frames.
fn export(dir: &Path) {
    std::fs::write(dir.join("classes.txt"), "cat\nraccoon\n").unwrap();
    for cam in ["yard", "gate"] {
        for day in ["2026-10-01", "2026-10-02"] {
            for i in 0..5 {
                let stem = format!("ir.{cam}.{day}.2026100{i}T000000000Z_x{i}");
                jpg(&dir.join("images").join(format!("{stem}.jpg")));
                let label = match i {
                    0 | 1 => "0 0.5 0.5 0.2 0.2\n",
                    2 | 3 => "1 0.4 0.4 0.3 0.2\n",
                    _ => "",
                };
                std::fs::create_dir_all(dir.join("labels")).unwrap();
                std::fs::write(dir.join("labels").join(format!("{stem}.txt")), label).unwrap();
            }
        }
    }
}

fn mps() -> Accelerator {
    Accelerator::Mps {
        name: "Apple M1 GPU".into(),
        memory_mb: 9000,
    }
}

fn cuda() -> Accelerator {
    Accelerator::Cuda {
        ordinal: 0,
        name: "NVIDIA GeForce GTX 1070".into(),
        compute_capability: ComputeCapability::new(6, 1),
        vram_mb: 8192,
        lane: TrainLane::Cu126,
    }
}

fn job(
    root: &Path,
    family: TrainFamily,
    size: &str,
    accel: Accelerator,
    platform: Platform,
) -> TrainJob {
    let exp = root.join("export");
    std::fs::create_dir_all(&exp).unwrap();
    if !exp.join("classes.txt").exists() {
        export(&exp);
    }
    let mut recipe = TrainRecipe::new(family, size).unwrap();
    recipe.epochs = 2;
    recipe.patience = 1;
    recipe.augment = crate::training::Augment::NIGHT;
    TrainJob {
        id: format!("run-{}", uuid::Uuid::new_v4().simple()),
        request: TrainRequest {
            recipe,
            datasets: vec![exp],
            include_public: false,
            scene: SceneFilter::NIGHT_IR,
            classes: None,
            rename: BTreeMap::new(),
            benchmark_sets: vec!["nir-night".into()],
            benchmark_devices: Vec::new(),
            allow_large: false,
            install_dir: None,
            gpu: None,
            excluded: Default::default(),
            balance: Default::default(),
            compare_group: None,
            // A repeat: the trainer's seed differs from the assembly seed (options.seed 0).
            train_seed: Some(2),
            ignore_memory_check: false,
        },
        name: format!("night-{}-test", family.base_name(size)),
        paths: TrainPaths::new(root, root.join("models")),
        run_dir: root.join("training").join("run1"),
        platform,
        accelerator: accel,
        options: dataset::Options::default(),
        root: root.to_path_buf(),
        timeout: Duration::from_secs(60),
        workers: Workers::Fixed(0),
        past_runs: Vec::new(),
        keep_work: false,
        export_only: None,
        headroom: crate::training::commit::now,
        reuse_from: Vec::new(),
    }
}

fn run(
    j: &TrainJob,
    fake: &TrainFake,
    hooks: &dyn Hooks,
    cancel: &AtomicBool,
) -> (Result<RunOutcome, TrainError>, Vec<(TrainStage, u8)>) {
    let mut stages = Vec::new();
    let r = run_training(
        j,
        fake,
        fake,
        hooks,
        &mut |p| {
            if let TrainReport::Stage { stage, percent, .. } = p {
                stages.push((stage, percent));
            }
        },
        cancel,
    );
    (r, stages)
}

#[test]
fn the_public_subset_is_not_downloaded_without_the_large_gate() {
    let t = tmp("public-gate");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.request.include_public = true;
    let fake = TrainFake::new();
    let hooks = RecHooks::default();
    let (r, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    let Err(e) = r else {
        panic!("a run with the public subset was not refused")
    };
    let e = format!("{e:#}");
    assert!(
        e.contains("large download") && e.contains("--allow-large"),
        "{e}"
    );
    let fetched = fake.inner.fetched.lock().unwrap().clone();
    assert!(
        !fetched.iter().any(|id| id == catalog::LILA_NIGHT_ID),
        "{fetched:?}"
    );
    assert!(hooks.registered.lock().unwrap().is_empty());
    // Allowed: the run downloads it.
    j.request.allow_large = true;
    let fake = TrainFake::new();
    let (r, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    if let Err(e) = &r {
        assert!(!format!("{e:#}").contains("--allow-large"), "{e:#}");
    }
    let fetched = fake.inner.fetched.lock().unwrap().clone();
    assert!(
        fetched.iter().any(|id| id == catalog::LILA_NIGHT_ID),
        "{fetched:?}"
    );
}

#[test]
fn a_run_trains_installs_registers_and_benchmarks() {
    let t = tmp("full");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake::new();
    let hooks = RecHooks::default();
    let (r, stages) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    let out = r.unwrap();
    // Every stage, in order, ending at 100%.
    let mut order: Vec<TrainStage> = Vec::new();
    for (s, _) in &stages {
        if order.last() != Some(s) {
            order.push(*s);
        }
    }
    assert_eq!(order, TrainStage::ALL.to_vec());
    let train_pcts: Vec<u8> = stages
        .iter()
        .filter(|(s, _)| *s == TrainStage::Train)
        .map(|(_, p)| *p)
        .collect();
    assert!(
        train_pcts.windows(2).all(|w| w[0] <= w[1]),
        "{train_pcts:?}"
    );
    assert!(
        train_pcts.contains(&25) && train_pcts.contains(&100),
        "{train_pcts:?}"
    );
    // Installed with provenance.
    let models = t.0.join("models");
    let o = &out.output;
    assert_eq!(o.onnx, models.join("night-yolo26n-test.onnx"));
    assert!(o.onnx.is_file() && o.yaml.is_file());
    assert_eq!(o.family, ModelFamilyKind::Yolo26);
    assert_eq!(o.classes, ["cat", "raccoon"]);
    assert_eq!(o.license, "AGPL-3.0");
    let prov: Provenance = serde_json::from_slice(&std::fs::read(&o.provenance).unwrap()).unwrap();
    assert_eq!(prov.license, "AGPL-3.0");
    assert_eq!(prov.base_weights.id, "model:yolo26n");
    assert!(!prov.exdark_used);
    assert_eq!(prov.datasets.len(), 1);
    assert_eq!(prov.datasets[0].kind, "review");
    assert_eq!(prov.onnx_sha256, manager::sha256_file(&o.onnx).unwrap());
    assert!(!models.join(".night-yolo26n-test.train-staging").exists());
    // Held-out frames from one of the two camera/day groups x 2 cameras.
    assert!(out.prepared.heldout_images > 0);
    assert_eq!(out.prepared.classes, ["cat", "raccoon"]);
    // Hooks.
    assert_eq!(hooks.registered.lock().unwrap().len(), 1);
    let b = hooks.benched.lock().unwrap();
    assert_eq!(b[0].0.as_deref(), out.prepared.heldout_dir.as_deref());
    assert_eq!(b[0].1, ["nir-night"]);
    assert_eq!(out.benchmark.as_ref().unwrap().ap50, Some(0.61));
    assert_eq!(
        out.baseline.as_ref().unwrap().model,
        "default+1",
        "the default ran on the same sets"
    );
    let base = out.baseline.as_ref().unwrap().summary.as_ref().unwrap();
    assert!(
        base.recall_cells.is_empty(),
        "a baseline keeps no recall cells"
    );
    // The commands.
    let cmds = fake.inner.cmds();
    let pip = cmds.iter().find(|c| c.contains(" pip install ")).unwrap();
    assert!(
        pip.contains("train-env") && !pip.contains("--torch-backend"),
        "{pip}"
    );
    let tc = fake.train_cmds.lock().unwrap();
    assert_eq!(tc.len(), 2, "self-check + training");
    let train = &tc[1];
    let d = train.display();
    for want in [
        "--trainer ultralytics",
        "--family yolo26",
        "--size n",
        "--device mps",
        "--seed 2",
        "--aug-dark 0.5",
        "--aug-gray 0.5",
        "--epochs 2",
    ] {
        assert!(d.contains(want), "{want} in {d}");
    }
    assert!(
        arg_after(train, "--weights")
            .unwrap()
            .ends_with("export-weights/yolo26n/yolo26n.pt")
    );
    assert!(
        arg_after(train, "--export-script")
            .unwrap()
            .ends_with("export_model.py")
    );
    assert!(
        train
            .env
            .iter()
            .any(|(k, v)| k == "PYTORCH_ENABLE_MPS_FALLBACK" && v == "1")
    );
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(log.contains("\"event\":\"epoch\""), "{log}");
    // The work dir (checkpoints) is gone; the prepared data stays.
    assert!(!j.run_dir.join("work").exists());
    assert!(j.run_dir.join("data/dataset.json").is_file());
    // The same name again is refused before anything runs.
    let n = fake.inner.runs.load(Ordering::SeqCst);
    let (again, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    assert!(again.unwrap_err().message.contains("already exist in"));
    assert_eq!(fake.inner.runs.load(Ordering::SeqCst), n);
}

#[test]
fn rfdetr_and_transformers_runs_pass_their_weights() {
    let t = tmp("weights");
    for (family, size, weights_end, trainer, service) in [
        (
            TrainFamily::Rfdetr,
            "nano",
            "train-weights/rfdetr-nano/rf-detr-nano.pth",
            "rfdetr",
            ModelFamilyKind::RfDetr,
        ),
        (
            TrainFamily::Rtdetrv2,
            "s",
            "train-weights/rtdetrv2-s",
            "transformers",
            ModelFamilyKind::Detr,
        ),
    ] {
        let j = job(&t.0, family, size, mps(), Platform::MACOS_ARM64);
        let fake = TrainFake::new();
        let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
        let out = r.unwrap();
        assert_eq!(out.output.family, service);
        assert_eq!(out.output.license, "Apache-2.0");
        let tc = fake.train_cmds.lock().unwrap();
        let train = tc.last().unwrap();
        assert!(
            arg_after(train, "--weights")
                .unwrap()
                .ends_with(weights_end),
            "{}",
            train.display()
        );
        assert!(train.display().contains(&format!("--trainer {trainer}")));
        assert_eq!(out.benchmark, None);
    }
}

/// N75: the class file, one of the two files a person copies to another machine, says what the
/// service cannot see in the outputs: the real `train_model.py` names family and size in it, after
/// a training and with `--export-only`. Its training, export and PyTorch are replaced, so this
/// needs only Python.
#[test]
fn the_script_names_the_family_in_its_class_file() {
    use crate::training::progress::test_python;
    let Some(python) = test_python::python3("train_model.py class file") else {
        return;
    };
    let t = tmp("script-class-file");
    for f in ["classes.txt", "train.txt", "valid.txt"] {
        std::fs::write(t.0.join(f), "cat\n").unwrap();
    }
    let code = r#"
import importlib.util, sys
from pathlib import Path
script, data, more = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
spec = importlib.util.spec_from_file_location("train_model", script)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
def export(a, *_):
    yaml = a.out_dir / f"{a.name}.yaml"
    yaml.write_text("NAMES:\n  - cat\n", encoding="utf-8")
    return {"onnx": "x", "yaml": yaml, "family": "rfdetr", "names": ["cat"]}
m.train_rfdetr = m.export_only = export
m.pick_device = lambda *_: "cpu"
m.device_info = dict
m.watch_parent = lambda: None
m.load_export_module = lambda _: None
sys.argv = [script, "--trainer", "rfdetr", "--family", "rfdetr", "--size", "nano", "--name", "night", "--weights", "w",
            "--data", str(data), "--out-dir", str(data), "--work", str(data / "work"), "--export-script", "e", *more]
sys.exit(m.main())
"#;
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/train_model.py");
    let data = t.0.to_str().unwrap();
    for more in [&[][..], &["--export-only", data][..]] {
        let args = [&["-I", "-c", code, script, data][..], more].concat();
        test_python::run(python, &args, "");
        let text = std::fs::read_to_string(t.0.join("night.yaml")).unwrap();
        // By line: Python ends them with CR LF on Windows.
        let lines: Vec<&str> = text.lines().collect();
        let want = ["NAMES:", "  - cat", "family: rfdetr", "size: nano"];
        assert_eq!(lines, want, "{more:?}");
        // The reader of 0.3.0 is this one: it takes the names and ignores the rest.
        let names = crate::model::classes::parse_class_names(&text).unwrap();
        assert_eq!(names, ["cat"]);
        assert!(crate::model::record::trained_rfdetr(&t.0.join("night.onnx")).0);
    }
}

#[test]
fn a_failed_comparison_is_a_note_and_a_failed_benchmark_skips_it() {
    let t = tmp("baseline-note");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let hooks = RecHooks {
        baseline_fails: true,
        ..RecHooks::default()
    };
    let (r, _) = run(&j, &TrainFake::new(), &hooks, &AtomicBool::new(false));
    let out = r.unwrap();
    assert!(out.benchmark.is_some(), "the run still succeeds");
    assert_eq!(
        out.baseline.unwrap().note.as_deref(),
        Some("no runtime for the default")
    );
    let t = tmp("baseline-none");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let hooks = RecHooks {
        bench_fails: true,
        ..RecHooks::default()
    };
    let (r, _) = run(&j, &TrainFake::new(), &hooks, &AtomicBool::new(false));
    assert_eq!(r.unwrap().baseline, None);
}

#[test]
fn cancel_kills_the_training_and_installs_nothing() {
    let t = tmp("cancel");
    let j = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake {
        hang: true,
        ..TrainFake::new()
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let (r, _) = std::thread::scope(|s| {
        // Cancel once the training command is running, however slow the earlier stages are.
        s.spawn(|| {
            while !fake
                .train_cmds
                .lock()
                .unwrap()
                .iter()
                .any(|c| !c.display().contains("--self-check"))
            {
                std::thread::sleep(Duration::from_millis(10));
            }
            cancel.store(true, Ordering::Relaxed);
        });
        run(&j, &fake, &NoHooks, &cancel)
    });
    let e = r.unwrap_err();
    assert!(e.cancelled, "{e:?}");
    assert_eq!(e.stage, Some(TrainStage::Train));
    assert!(!t.0.join("models/night-yolo26s-test.onnx").exists());
    assert!(
        !t.0.join("models/.night-yolo26s-test.train-staging")
            .exists()
    );
}

#[test]
fn gpu_out_of_memory_says_to_lower_the_batch() {
    let t = tmp("oom");
    let j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "small",
        cuda(),
        Platform::LINUX_X64,
    );
    let fake = TrainFake {
        cuda: true,
        mps: false,
        fail_lines: vec![
            "Traceback (most recent call last):",
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB",
        ],
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Train));
    assert!(e.message.contains("GPU ran out of memory"), "{}", e.message);
    // Retried at half the batch down to 1, then the advice names the last batch.
    assert!(e.message.contains("smaller batch (now 1)"), "{}", e.message);
    let batches: Vec<String> = fake
        .train_cmds
        .lock()
        .unwrap()
        .iter()
        .filter(|c| !c.display().contains("--self-check"))
        .map(|c| arg_after(c, "--batch").unwrap().display().to_string())
        .collect();
    assert_eq!(batches, ["4", "2", "1"]);
    // The CUDA lock came from the cu126 index.
    let pip = fake
        .inner
        .cmds()
        .into_iter()
        .find(|c| c.contains(" pip install "))
        .unwrap();
    assert!(pip.contains("--torch-backend cu126"), "{pip}");
}

/// The batches of the training commands `fake` ran (not the self-check).
fn train_batches(fake: &TrainFake) -> Vec<u32> {
    fake.train_cmds
        .lock()
        .unwrap()
        .iter()
        .filter(|c| !c.display().contains("--self-check"))
        .map(|c| {
            arg_after(c, "--batch")
                .unwrap()
                .to_str()
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect()
}

#[test]
fn out_of_memory_early_retries_at_half_the_batch_and_keeps_the_batch_that_ran() {
    let t = tmp("oom-retry");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        mps(),
        Platform::MACOS_ARM64,
    );
    j.request.recipe.batch = 16;
    let fake = TrainFake {
        oom_above: Some(4),
        oom_epochs: 1,
        ..TrainFake::new()
    };
    let mut lines = Vec::new();
    let mut batches_reported = Vec::new();
    let mut details = Vec::new();
    let mut last = None;
    let r = run_training(
        &j,
        &fake,
        &fake,
        &NoHooks,
        &mut |p| match p {
            TrainReport::Line(l) => lines.push(l.to_string()),
            TrainReport::Batch(b) => batches_reported.push(b),
            TrainReport::Progress(tp) => {
                details.push(tp.describe());
                last = Some(tp.clone());
            }
            _ => {}
        },
        &AtomicBool::new(false),
    );
    let out = r.unwrap();
    assert_eq!(train_batches(&fake), [16, 8, 4]);
    assert_eq!(batches_reported, [8, 4]);
    assert!(
        lines
            .iter()
            .any(|l| l == "out of GPU memory at batch 16, retrying with batch 8"),
        "{lines:?}"
    );
    assert!(
        details
            .iter()
            .any(|d| d.contains("(out of GPU memory at batch 8, retrying with batch 4)")),
        "{details:?}"
    );
    // The provenance records the batch that trained.
    let prov: Provenance =
        serde_json::from_slice(&std::fs::read(&out.output.provenance).unwrap()).unwrap();
    assert_eq!(prov.recipe.batch, 4);
    // The progress carries the batch that trains (the fake's start event has none) and the
    // run's settings: RF-DETR's small-dataset rates, its cosine schedule to 0.1.
    let last = last.unwrap();
    assert_eq!(last.batch_size, Some(4));
    let s = last.settings.unwrap();
    assert_eq!(
        (s.lr, s.lr_encoder, s.lr_schedule, s.lr_min_factor),
        (
            Some(5e-5),
            Some(7.5e-5),
            crate::training::recipe::LrSchedule::Cosine,
            0.1
        )
    );
    assert_eq!((s.batch, s.epochs, s.seed), (16, 2, j.request.train_seed));
    assert_eq!(s.scene.as_deref(), Some(j.request.scene.as_str()));
    assert_eq!(s.gpu.as_deref(), Some(j.accelerator.name()));
    assert!(s.workers.is_some());
    // macOS: the MPS allocator is capped, RF-DETR gets its multi-scale choice (9000 MB: auto
    // keeps it on at batch 4).
    let cmds = fake.train_cmds.lock().unwrap();
    let train = cmds
        .iter()
        .rfind(|c| !c.display().contains("--self-check"))
        .unwrap();
    if std::env::var_os("PYTORCH_MPS_HIGH_WATERMARK_RATIO").is_none() {
        assert!(
            train
                .env
                .iter()
                .any(|(k, v)| k == "PYTORCH_MPS_HIGH_WATERMARK_RATIO" && v == "1.0"),
            "{:?}",
            train.env
        );
    }
    assert_eq!(
        arg_after(train, "--multi-scale").unwrap().to_str(),
        Some("on")
    );
    // A tiny training split: RF-DETR's small-dataset learning rates. Patience 2 of 2 epochs is
    // no early stop, so no anneal either.
    for (k, v) in [
        ("--lr", "0.00005"),
        ("--lr-encoder", "0.000075"),
        ("--anneal", "0"),
    ] {
        assert_eq!(arg_after(train, k).unwrap().to_str(), Some(v), "{k}");
    }
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains("# lr: 0.00005, encoder 0.000075 (")
            && log.contains("unique training frames < 1000: lower than RF-DETR's default"),
        "{log}"
    );
}

/// Balancing repeats frames; the learning rate and its log line count each frame once.
#[test]
fn the_learning_rate_log_counts_unique_frames_under_balancing() {
    let t = tmp("lr-unique");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        mps(),
        Platform::MACOS_ARM64,
    );
    // More cats than raccoons, on another day.
    let exp = t.0.join("export");
    for i in 0..9 {
        let stem = format!("ir.yard.2026-10-03.2026100{i}T000000000Z_c{i}");
        jpg(&exp.join("images").join(format!("{stem}.jpg")));
        std::fs::write(
            exp.join("labels").join(format!("{stem}.txt")),
            "0 0.5 0.5 0.2 0.2\n",
        )
        .unwrap();
    }
    j.request.balance = dataset::Balance {
        axes: dataset::Balance::parse_axes("class").unwrap(),
        strength: 1.0,
        ..dataset::Balance::default()
    };
    let fake = TrainFake::new();
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let p = r.unwrap().prepared;
    assert!(p.train_images > p.train_frames, "{p:?}");
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains(&format!(
            "({} unique training frames < 1000: lower than RF-DETR's default",
            p.train_frames
        )),
        "{log}"
    );
    let groups = dataset::valid_groups_text(&p.valid_groups).unwrap();
    assert!(log.contains(&format!("dataset: {groups}")), "{log}");
}

#[test]
fn rfdetr_with_early_stopping_anneals_before_it_stops() {
    let t = tmp("anneal");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        cuda(),
        Platform::LINUX_X64,
    );
    j.request.recipe.epochs = 30;
    j.request.recipe.patience = 12;
    j.request.recipe.patience_recommended = false;
    j.request.recipe.lr = Some(2e-4);
    j.request.recipe.lr_schedule = Some(crate::training::recipe::LrSchedule::Step);
    j.request.recipe.lr_min_factor = Some(0.2);
    j.request.recipe.select_metric = crate::training::recipe::SelectMetric::F2;
    let fake = TrainFake {
        cuda: true,
        mps: false,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    let cmds = fake.train_cmds.lock().unwrap();
    let train = cmds
        .iter()
        .rfind(|c| !c.display().contains("--self-check"))
        .unwrap();
    for (k, v) in [
        ("--patience", "12"),
        ("--anneal", "6"),
        ("--lr", "0.0002"),
        ("--lr-encoder", "0.0003"),
        ("--lr-scheduler", "step"),
        ("--lr-min-factor", "0.2"),
        ("--select-metric", "f2"),
    ] {
        assert_eq!(arg_after(train, k).unwrap().to_str(), Some(v), "{k}");
    }
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains(
            "patience 12 (set); F2 averaged over the last 3 epochs; at a stop point the \
             learning rate is lowered over 6 more epochs, then training stops"
        ),
        "{log}"
    );
    assert!(
        log.contains(
            "# lr: 0.0002, encoder 0.0003 (set); schedule step (set), anneal factor 0.2 (set)"
        ),
        "{log}"
    );
}

#[test]
fn out_of_memory_after_the_first_epochs_or_at_batch_1_is_not_retried() {
    let t = tmp("oom-late");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", cuda(), Platform::LINUX_X64);
    j.request.recipe.batch = 16;
    let fake = TrainFake {
        cuda: true,
        mps: false,
        oom_above: Some(4),
        oom_epochs: OOM_RETRY_EPOCHS as u32,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert!(
        e.message.contains("smaller batch (now 16)"),
        "{}",
        e.message
    );
    assert_eq!(train_batches(&fake), [16]);
    // CUDA: no MPS settings, no RF-DETR option.
    let cmds = fake.train_cmds.lock().unwrap();
    let train = cmds
        .iter()
        .rfind(|c| !c.display().contains("--self-check"))
        .unwrap();
    assert!(
        !train
            .env
            .iter()
            .any(|(k, _)| k.starts_with("PYTORCH_MPS_HIGH"))
    );
    assert!(arg_after(train, "--multi-scale").is_none());
    drop(cmds);
    let t2 = tmp("oom-one");
    let mut j = job(&t2.0, TrainFamily::Yolo26, "n", cuda(), Platform::LINUX_X64);
    j.request.recipe.batch = 1;
    let fake = TrainFake {
        cuda: true,
        mps: false,
        oom_above: Some(0),
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    assert!(r.unwrap_err().message.contains("GPU ran out of memory"));
    assert_eq!(train_batches(&fake), [1]);
}

#[test]
fn multi_scale_auto_turns_off_when_batch_4_does_not_fit() {
    use crate::training::estimate::Target;
    let mps = Target::Mps;
    let cuda = Target::Cuda(crate::backend::detect::ComputeCapability::new(6, 1));
    let mut r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    // 16 GB Mac share: batch 4 fits with multi-scale.
    assert!(r.multi_scale_on(9830, mps));
    // 6 GB of a Mac: batch 4 at 544 px does not (1500 + 4 x 650 x 2.0 = 6.7 GB > 5.4 GB).
    assert!(!r.multi_scale_on(6144, mps));
    // A 6 GB CUDA card does (measured: 3.1 GB at batch 4; 1000 + 4 x 325 x 2.0 = 3.6 GB), a
    // 3 GB one does not (2.7 GB usable).
    assert!(r.multi_scale_on(6144, cuda));
    assert!(!r.multi_scale_on(3072, cuda));
    r.multi_scale = super::super::recipe::MultiScale::On;
    assert!(r.multi_scale_on(6144, mps));
    r.multi_scale = super::super::recipe::MultiScale::Off;
    assert!(!r.multi_scale_on(100_000, cuda));
    let y = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
    assert!(!y.multi_scale_on(100_000, cuda));
    // Stored only when not auto.
    let text =
        serde_json::to_string(&TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap()).unwrap();
    assert!(!text.contains("multi_scale"), "{text}");
    assert!(
        serde_json::to_string(&r)
            .unwrap()
            .contains(r#""multi_scale":"off""#)
    );
}

#[test]
fn a_chosen_gpu_trains_on_its_device_in_its_lanes_environment() {
    let t = tmp("gpu");
    // The second GPU of a machine, a Blackwell card: CUDA 13.0 build.
    let accel = Accelerator::Cuda {
        ordinal: 1,
        name: "NVIDIA GeForce RTX 5090".into(),
        compute_capability: ComputeCapability::new(12, 0),
        vram_mb: 32768,
        lane: TrainLane::Cu130,
    };
    let j = job(&t.0, TrainFamily::Yolo26, "n", accel, Platform::LINUX_X64);
    let fake = TrainFake {
        cuda: true,
        mps: false,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    let cmds = fake.train_cmds.lock().unwrap().clone();
    assert_eq!(cmds.len(), 2, "self-check, training");
    for c in &cmds {
        assert_eq!(
            arg_after(c, "--device").unwrap().to_str(),
            Some("cuda:1"),
            "{}",
            c.display()
        );
    }
    let pip = fake
        .inner
        .cmds()
        .into_iter()
        .find(|c| c.contains(" pip install "))
        .unwrap();
    assert!(pip.contains("--torch-backend cu130"), "{pip}");
    assert!(env::train_env_ready(&j.paths, j.platform, TrainLane::Cu130));
    assert!(!env::train_env_ready(
        &j.paths,
        j.platform,
        TrainLane::Cu126
    ));
}

/// The self-checks among the commands `fake` ran.
fn self_checks(fake: &TrainFake) -> usize {
    fake.train_cmds
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.display().contains("--self-check"))
        .count()
}

#[test]
fn an_unchanged_self_check_runs_once_and_any_change_or_failure_runs_it_again() {
    let t = tmp("self-check-once");
    let mut n = 0;
    let mut next = |t: &Tmp| {
        n += 1;
        let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
        j.name = format!("night-yolo26n-test{n}");
        j.run_dir = t.0.join("training").join(format!("run{n}"));
        j
    };
    let hooks = RecHooks::default();
    let go = |j: &TrainJob, fake: &TrainFake| run(j, fake, &hooks, &AtomicBool::new(false)).0;
    // The first run checks and records the pass.
    let fake = TrainFake::new();
    go(&next(&t), &fake).unwrap();
    assert_eq!(self_checks(&fake), 1);
    let marker =
        crate::training::self_check::marker_path(&TrainPaths::new(&t.0, t.0.join("models")));
    assert!(marker.is_file(), "a passed check is recorded");
    // The next run on the same environment, scripts and GPU skips it and says so.
    let fake = TrainFake::new();
    let j = next(&t);
    let out = go(&j, &fake).unwrap();
    assert_eq!(self_checks(&fake), 0, "skipped");
    assert_eq!(fake.train_cmds.lock().unwrap().len(), 1, "training only");
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains("self-check skipped (unchanged since "),
        "{log}"
    );
    assert_eq!(
        out.output.classes,
        ["cat", "raccoon"],
        "the run itself is unchanged"
    );
    // A rebuilt environment (its marker rewritten): checked again.
    let env_marker =
        t.0.join("tools/train-env")
            .join(crate::resources::export::ENV_MARKER);
    let mut bytes = std::fs::read(&env_marker).unwrap();
    bytes.push(b'\n');
    std::fs::write(&env_marker, bytes).unwrap();
    let fake = TrainFake::new();
    go(&next(&t), &fake).unwrap();
    assert_eq!(self_checks(&fake), 1, "env changed");
    // Another GPU: its own check.
    let fake = TrainFake::new();
    let mut j = next(&t);
    j.accelerator = Accelerator::Mps {
        name: "Apple M2 GPU".into(),
        memory_mb: 9000,
    };
    go(&j, &fake).unwrap();
    assert_eq!(self_checks(&fake), 1, "another GPU");
    // A damaged marker file: checked again (and repaired).
    std::fs::write(&marker, b"{damaged").unwrap();
    let fake = TrainFake::new();
    go(&next(&t), &fake).unwrap();
    assert_eq!(self_checks(&fake), 1, "damaged marker");
    // A training process that fails (after a skipped check) forgets the pass.
    let fake = TrainFake {
        fail_lines: vec!["RuntimeError: something broke"],
        ..TrainFake::new()
    };
    let e = go(&next(&t), &fake).unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Train));
    assert_eq!(self_checks(&fake), 0, "skipped before the failure");
    let fake = TrainFake::new();
    go(&next(&t), &fake).unwrap();
    assert_eq!(self_checks(&fake), 1, "after a failed training");
}

#[test]
fn a_self_check_without_the_gpu_stops_early() {
    let t = tmp("nogpu");
    let j = job(
        &t.0,
        TrainFamily::Yolo11,
        "n",
        cuda(),
        Platform::WINDOWS_X64,
    );
    let fake = TrainFake {
        cuda: false,
        mps: false,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::SelfCheck));
    assert!(
        e.message.contains("does not see the NVIDIA GPU"),
        "{}",
        e.message
    );
    assert_eq!(fake.train_cmds.lock().unwrap().len(), 1);
}

#[test]
fn a_class_mismatch_from_the_trainer_is_an_error() {
    let t = tmp("classes");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake {
        wrong_classes: Some(vec!["cat".into()]),
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert!(e.message.contains("classes"), "{}", e.message);
    assert!(!t.0.join("models/night-yolo26n-test.onnx").exists());
}

#[test]
fn every_refused_report_leaves_no_staging_and_installs_nothing() {
    let cases = [
        (
            "no-done",
            TrainFake {
                no_done_report: true,
                ..TrainFake::new()
            },
            "without reporting",
        ),
        (
            "family",
            TrainFake {
                wrong_family: Some("rfdetr"),
                ..TrainFake::new()
            },
            "expected yolo26",
        ),
        (
            "classes",
            TrainFake {
                wrong_classes: Some(vec!["cat".into()]),
                ..TrainFake::new()
            },
            "has classes",
        ),
    ];
    for (tag, fake, says) in cases {
        let t = tmp(tag);
        let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
        let hooks = RecHooks::default();
        let (r, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
        let e = r.unwrap_err();
        assert!(e.message.contains(says), "{tag}: {}", e.message);
        let models = t.0.join("models");
        assert!(
            !models.join(".night-yolo26n-test.train-staging").exists(),
            "{tag}: staging left"
        );
        assert!(!models.join("night-yolo26n-test.onnx").exists(), "{tag}");
        assert!(hooks.registered.lock().unwrap().is_empty(), "{tag}");
    }
}

#[test]
fn a_run_installs_into_the_chosen_folder() {
    let t = tmp("install-dir");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let elsewhere = t.0.join("elsewhere").join("models");
    j.request.install_dir = Some(elsewhere.clone());
    assert_eq!(j.install_dir(), elsewhere.as_path());
    let fake = TrainFake::new();
    let hooks = RecHooks::default();
    let (r, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    let o = r.unwrap().output;
    assert_eq!(o.onnx, elsewhere.join("night-yolo26n-test.onnx"));
    assert_eq!(o.yaml, elsewhere.join("night-yolo26n-test.yaml"));
    assert_eq!(
        o.provenance,
        elsewhere.join("night-yolo26n-test.provenance.json")
    );
    assert!(o.onnx.is_file() && o.yaml.is_file() && o.provenance.is_file());
    assert!(!t.0.join("models/night-yolo26n-test.onnx").exists());
    assert!(!elsewhere.join(".night-yolo26n-test.train-staging").exists());
    // The hooks get the installed paths (registered and benchmarked from there).
    assert_eq!(hooks.registered.lock().unwrap()[0].onnx, o.onnx);
    // The config entry points at the real file (absolute: outside the data root here).
    let mut c = crate::config::Config {
        download_dir: Some(t.0.join("root")),
        ..crate::config::Config::default()
    };
    crate::training::cli::add_trained_model(&mut c, &o).unwrap();
    let m = c
        .models
        .iter()
        .find(|m| m.effective_name() == "night-yolo26n-test")
        .unwrap();
    assert_eq!(
        c.data_path(&m.path).canonicalize().unwrap(),
        o.onnx.canonicalize().unwrap()
    );
    // The same name again in that folder is refused before anything runs.
    let (again, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    assert!(again.unwrap_err().message.contains("already exist in"));
}

#[test]
fn requests_round_trip_and_old_records_load() {
    let t = tmp("roundtrip");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    // Without an install folder the key is not written.
    let text = serde_json::to_string(&j.request).unwrap();
    assert!(!text.contains("install_dir"), "{text}");
    j.request.install_dir = Some(t.0.join("dst"));
    let text = serde_json::to_string(&j.request).unwrap();
    let back: TrainRequest = serde_json::from_str(&text).unwrap();
    assert_eq!(back, j.request);
    // A runs.json written before the field existed still loads.
    let old = r#"[{"id":"20260101-000000-abcd","name":"night-x","created":"2026-01-01T00:00:00Z",
        "request":{"recipe":RECIPE,"datasets":["/e"],"include_public":false,"scene":"all"},
        "device":"mps","state":"done","stage":null,"step":8,"steps":8,"percent":100,
        "detail":"","run_dir":"/t/run"}]"#
        .replace("RECIPE", &serde_json::to_string(&j.request.recipe).unwrap());
    let store = t.0.join("runs.json");
    std::fs::write(&store, old).unwrap();
    let recs = service::load_records(&store);
    assert_eq!(recs.len(), 1, "the old record loads");
    assert_eq!(recs[0].request.install_dir, None);
}

#[test]
fn the_queue_moves_to_another_training_folder_only_when_idle() {
    let t = tmp("store");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let old = t.0.join("old").join("runs.json");
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(old.clone()),
    );
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("old/a");
    let ida = svc.enqueue(a).unwrap();
    let new = t.0.join("new").join("runs.json");
    assert!(
        svc.set_store(&new)
            .unwrap_err()
            .contains("queued or running")
    );
    assert_eq!(svc.store().as_deref(), Some(old.as_path()));
    svc.cancel(&ida);
    svc.wait(&ida, Duration::from_secs(10)).unwrap();
    // Idle: the queue reads and writes the new folder; the old runs stay where they were.
    assert!(svc.set_store(&new).unwrap());
    assert!(!svc.set_store(&new).unwrap(), "already there");
    assert_eq!(svc.store().as_deref(), Some(new.as_path()));
    assert!(svc.runs().is_empty());
    assert!(svc.tasks().is_empty());
    assert_eq!(service::load_records(&old).len(), 1);
    // And back: the old folder's runs show again.
    assert!(svc.set_store(&old).unwrap());
    assert_eq!(svc.runs().len(), 1);
    svc.shutdown();
}

/// The run form of `a_cancel_that_read_queued_just_before_the_start_is_not_lost`: a cancel that
/// lost the race must stop the trainer, and the record must not say Cancelled while it runs on.
#[test]
fn a_cancel_racing_the_start_of_a_run_stops_it() {
    let t = tmp("cancel-race");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(t.0.join("runs.json")),
    );
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("a");
    let mut b = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("b");
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    let running = |id: &str| svc.get(id).is_some_and(|r| r.state == RunState::Running);
    let until = |id: &str| {
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while !running(id) && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        running(id)
    };
    assert!(until(&ida), "the first run never started");
    assert!(svc.cancel_queued_run(&ida));
    // The queue is free only once the trainer stopped.
    assert!(until(&idb), "the first run is still training");
    svc.cancel(&idb);
    svc.wait(&idb, Duration::from_secs(10)).unwrap();
    svc.shutdown();
}

#[test]
fn a_failed_benchmark_keeps_the_model() {
    let t = tmp("bench");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake::new();
    let hooks = RecHooks {
        bench_fails: true,
        ..RecHooks::default()
    };
    let (r, _) = run(&j, &fake, &hooks, &AtomicBool::new(false));
    let out = r.unwrap();
    assert!(out.output.onnx.is_file());
    assert_eq!(out.benchmark, None);
    assert!(
        out.benchmark_error
            .as_deref()
            .unwrap()
            .contains("no runtime")
    );
}

const LINUX_HOST: HostMemory = HostMemory {
    windows: false,
    workers: 2,
    commit: None,
};

#[test]
fn classify_names_the_gpu_failures() {
    let r = TrainRecipe::new(TrainFamily::Yolo26, "m").unwrap();
    let l = |s: &str| vec![s.to_string()];
    assert!(
        classify_train_failure(
            &l("RuntimeError: MPS backend out of memory"),
            &r,
            &LINUX_HOST
        )
        .unwrap()
        .contains("batch (now 8)")
    );
    assert!(
        classify_train_failure(
            &l("CUDA error: no kernel image is available for execution"),
            &r,
            &LINUX_HOST
        )
        .unwrap()
        .contains("no kernels")
    );
    assert!(classify_train_failure(&l("all fine"), &r, &LINUX_HOST).is_none());
}

/// Lines of the incident (RF-DETR nano on a GTX 1070 Ti, Windows, a 5.6 GB fixed paging file):
/// the WDDM CUDA allocation that fails with GPU memory free, then the CPU allocation.
const WDDM_OOM: &str = r"[W1029 16:54:57.000000000 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 20971520 bytes (free: 6624903168, total: 8589803520).
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 8.00 GiB of which 6.17 GiB is free. Of the allocated memory 845.46 MiB is allocated by PyTorch, and 4.54 MiB is reserved by PyTorch but unallocated.
Traceback (most recent call last):
    return self._apply(lambda t: t.cpu())
RuntimeError: [enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory: you tried to allocate 262144 bytes.";

/// The incident's last attempt: the validation workers fail to start at the end of epoch 1.
const HOST_OOM: &str = r#"Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "C:	\Lib\multiprocessing\spawn.py", line 122, in spawn_main
OSError: [WinError 1455] The paging file is too small for this operation to complete. Error loading "C:	\Lib\site-packages	orch\lib\cufft64_11.dll" or one of its dependencies.
OSError: [WinError 1450] Insufficient system resources exist to complete the requested service: 'C:\t\DLLs'
RuntimeError: [enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: not enough memory: you tried to allocate 3993600 bytes.
RuntimeError: can't start new thread"#;

#[test]
fn host_out_of_memory_is_not_a_gpu_failure() {
    let l = |s: &str| -> Vec<String> { s.lines().map(str::to_string).collect() };
    // WDDM: "CUDA out of memory" with the CPU allocator failing too = the host.
    let wddm = l(WDDM_OOM);
    assert!(
        host_out_of_memory_line(&wddm)
            .unwrap()
            .contains("DefaultCPUAllocator")
    );
    assert_eq!(out_of_memory_line(&wddm), None);
    // The paging file line wins over the later, vaguer ones.
    let spawn = l(HOST_OOM);
    assert!(
        host_out_of_memory_line(&spawn)
            .unwrap()
            .contains("[WinError 1455]")
    );
    // A real GPU OOM stays one; `torch.OutOfMemoryError` is not Python's `MemoryError`.
    let gpu = l("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB");
    assert_eq!(host_out_of_memory_line(&gpu), None);
    assert!(out_of_memory_line(&gpu).is_some());
    assert!(host_out_of_memory_line(&l("MemoryError: Unable to allocate 3.1 GiB")).is_some());
    assert!(
        host_out_of_memory_line(&l(
            "RuntimeError: DataLoader worker (pid 4242) is killed by signal: Killed."
        ))
        .is_some()
    );

    let mut r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    r.batch = 4;
    let windows = HostMemory {
        windows: true,
        workers: 5,
        commit: Some(crate::training::Commit {
            limit: 21_300 << 20,
            available: 2 << 30,
        }),
    };
    let m = classify_train_failure(&wddm, &r, &windows).unwrap();
    assert!(
        m.starts_with("training ran out of system memory (RuntimeError: [enforce fail"),
        "{m}"
    );
    assert!(
        m.contains("each of the 5 data loader workers loads PyTorch (~1 GB each); commit 18.8 of 20.8 GB was in use when training started."),
        "{m}"
    );
    assert!(m.contains("Let Windows manage the paging file size"), "{m}");
    assert!(m.contains("training.workers to 0"), "{m}");
    assert!(m.ends_with("then train again"), "{m}");
    assert!(!m.contains("GPU"), "{m}");
    // Down to no workers: the advice is the paging file alone.
    let m = classify_train_failure(
        &spawn,
        &r,
        &HostMemory {
            workers: 0,
            commit: None,
            ..windows
        },
    )
    .unwrap();
    assert!(m.contains("[WinError 1455]"), "{m}");
    assert!(m.contains("(no data loader workers)"), "{m}");
    assert!(
        !m.contains("training.workers") && !m.contains("commit"),
        "{m}"
    );
    let m = classify_train_failure(&spawn, &r, &LINUX_HOST).unwrap();
    assert!(m.contains("Close other programs or add swap"), "{m}");
}

/// The `--workers` of the training commands `fake` ran (not the self-check).
fn train_workers(fake: &TrainFake) -> Vec<u32> {
    fake.train_cmds
        .lock()
        .unwrap()
        .iter()
        .filter(|c| !c.display().contains("--self-check"))
        .map(|c| {
            arg_after(c, "--workers")
                .unwrap()
                .to_str()
                .unwrap()
                .parse()
                .unwrap()
        })
        .collect()
}

#[test]
fn out_of_system_memory_halves_the_workers_and_keeps_the_batch() {
    let t = tmp("host-oom");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        cuda(),
        Platform::LINUX_X64,
    );
    j.request.recipe.batch = 4;
    j.workers = Workers::Fixed(5);
    let fake = TrainFake {
        cuda: true,
        mps: false,
        host_oom_above: Some(1),
        ..TrainFake::new()
    };
    let mut lines = Vec::new();
    let mut batches_reported = Vec::new();
    let mut resources = Vec::new();
    let r = run_training(
        &j,
        &fake,
        &fake,
        &NoHooks,
        &mut |p| match p {
            TrainReport::Line(l) => lines.push(l.to_string()),
            TrainReport::Batch(b) => batches_reported.push(b),
            TrainReport::Resources(x) => resources.push(x.clone()),
            _ => {}
        },
        &AtomicBool::new(false),
    );
    let out = r.unwrap();
    assert_eq!(train_workers(&fake), [5, 2, 1]);
    assert_eq!(train_batches(&fake), [4, 4, 4]);
    assert!(batches_reported.is_empty(), "{batches_reported:?}");
    // One report, of the attempt that trained: 1 worker x 2 loaders, forced, the fewest workers
    // that ran out of memory (2), and this machine.
    let [res] = &resources[..] else {
        panic!("{resources:?}")
    };
    assert_eq!((res.workers, res.loaders, res.forced), (1, 2, true));
    assert_eq!((res.limit, res.host_oom), (None, Some(2)));
    assert!(res.samples >= 1, "{res:?}");
    assert_eq!(
        res.machine,
        crate::training::workers::Machine::now(&j.accelerator)
    );
    assert!(
        lines
            .iter()
            .any(|l| l == "out of system memory with 5 data loader workers, retrying with 2"),
        "{lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l == "out of system memory with 2 data loader workers, retrying with 1"),
        "{lines:?}"
    );
    let prov: Provenance =
        serde_json::from_slice(&std::fs::read(&out.output.provenance).unwrap()).unwrap();
    assert_eq!(prov.recipe.batch, 4);
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains("# data loader workers: 5 (training.workers)"),
        "{log}"
    );

    // Never enough: 5 -> 2 -> 1 -> 0, then the host message (not the GPU's).
    let t2 = tmp("host-oom-all");
    let mut j = job(
        &t2.0,
        TrainFamily::Rfdetr,
        "nano",
        cuda(),
        Platform::LINUX_X64,
    );
    j.request.recipe.batch = 4;
    j.workers = Workers::Fixed(5);
    let fake = TrainFake {
        cuda: true,
        mps: false,
        fail_lines: WDDM_OOM.lines().collect(),
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(train_workers(&fake), [5, 2, 1, 0]);
    assert_eq!(train_batches(&fake), [4, 4, 4, 4]);
    assert!(
        e.message.starts_with("training ran out of system memory"),
        "{}",
        e.message
    );
    assert!(
        e.message.contains("(no data loader workers)"),
        "{}",
        e.message
    );
}

#[test]
fn stage_spans_cover_the_bar() {
    assert_eq!(TrainStage::Setup.overall(0), 0);
    assert_eq!(TrainStage::Train.overall(50), 56);
    assert_eq!(TrainStage::Benchmark.overall(100), 100);
    let mut last = 0;
    for s in TrainStage::ALL {
        assert!(s.overall(0) >= last);
        last = s.overall(100);
    }
}

#[test]
fn the_queue_runs_one_at_a_time_cancels_and_persists() {
    let t = tmp("queue");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let store = t.0.join("training").join("runs.json");
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("training/a");
    let mut b = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("training/b");
    let mut dup = a.clone();
    dup.id = "other".into();
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    assert!(svc.enqueue(dup).unwrap_err().contains("already queued"));
    // a runs (hangs in training), b waits.
    let deadline = Instant::now() + Duration::from_secs(10);
    while svc.get(&ida).unwrap().stage != Some(TrainStage::Train) {
        assert!(Instant::now() < deadline, "{:?}", svc.get(&ida));
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(svc.get(&idb).unwrap().state, RunState::Queued);
    assert!(svc.busy());
    // Cancel the queued one, then the running one.
    assert!(svc.cancel(&idb));
    assert_eq!(svc.get(&idb).unwrap().state, RunState::Cancelled);
    assert!(svc.cancel(&ida));
    let ra = svc.wait(&ida, Duration::from_secs(10)).unwrap();
    assert_eq!(ra.state, RunState::Cancelled, "{}", ra.describe());
    assert!(!svc.busy());
    assert!(svc.remove(&idb).is_ok());
    svc.shutdown();
    let saved = service::load_records(&store);
    assert_eq!(saved.len(), 1);
    assert_eq!(saved[0].id, ida);
    assert_eq!(saved[0].state, RunState::Cancelled);
    // A record left running by a stopped process reads back as interrupted.
    let mut stale = saved[0].clone();
    stale.state = RunState::Running;
    std::fs::write(&store, serde_json::to_vec(&vec![stale]).unwrap()).unwrap();
    let back = service::load_records(&store);
    assert_eq!(back[0].state, RunState::Failed);
    assert!(back[0].error.as_deref().unwrap().contains("interrupted"));
}

#[test]
fn finish_now_writes_the_stop_file_and_the_run_exports_its_best_epoch() {
    let t = tmp("finish");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("training/a");
    // A stale request of an earlier attempt does not end this one.
    std::fs::create_dir_all(a.run_dir.join("work")).unwrap();
    std::fs::write(stop_file(&a.run_dir), "old").unwrap();
    let mut b = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("training/b");
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    assert!(svc.finish(&idb).unwrap_err().contains("only a running run"));
    let deadline = Instant::now() + Duration::from_secs(10);
    while svc
        .get(&ida)
        .unwrap()
        .progress
        .is_none_or(|p| p.history.is_empty())
    {
        assert!(Instant::now() < deadline, "{:?}", svc.get(&ida));
        std::thread::sleep(Duration::from_millis(10));
    }
    let args = fake.train_cmds.lock().unwrap().last().unwrap().clone();
    // The recommended-style patience 1 doubles on the tiny validation split (at most the 2
    // epochs); the mAP is averaged over 3 epochs.
    for (k, v) in [
        ("--patience", "2"),
        ("--min-epochs", "10"),
        ("--min-delta", "0.001"),
        ("--smooth", "3"),
        ("--anneal", "0"),
    ] {
        assert_eq!(arg_after(&args, k).unwrap(), PathBuf::from(v), "{k}");
    }
    // YOLO: no typed learning rate, none passed (no encoder rate for any YOLO).
    assert!(arg_after(&args, "--lr").is_none());
    assert!(arg_after(&args, "--lr-encoder").is_none());
    // No schedule set: the script picks the trainer's own.
    assert!(arg_after(&args, "--lr-scheduler").is_none());
    assert!(arg_after(&args, "--lr-min-factor").is_none());
    assert!(arg_after(&args, "--select-metric").is_none());
    let stop = arg_after(&args, "--stop-file").unwrap();
    assert_eq!(PathBuf::from(&stop), stop_file(&t.0.join("training/a")));
    assert!(!stop.exists(), "the stale request was removed");
    // Paused: finishing resumes it.
    assert!(svc.pause(&ida));
    let msg = svc.finish(&ida).unwrap();
    assert!(msg.contains("after the current epoch"), "{msg}");
    assert!(stop.exists());
    let r = svc.wait(&ida, Duration::from_secs(10)).unwrap();
    assert_eq!(r.state, RunState::Done, "{}", r.describe());
    let p = r.progress.unwrap();
    assert_eq!(
        p.stopped,
        Some(crate::training::progress::Stop {
            reason: "finish".into(),
            epoch: 1,
            best_epoch: 1
        })
    );
    let e = svc.finish(&ida).unwrap_err();
    assert!(e.contains("only a running run"), "{e}");
    let log = std::fs::read_to_string(t.0.join("training/a").join(LOG_FILE)).unwrap();
    assert!(
        log.contains(
            "validation images (< 50): patience 2 instead of 1; mAP averaged over the last 3 epochs"
        ),
        "{log}"
    );
    assert!(svc.cancel(&idb));
    svc.shutdown();
}

/// What `j`'s training left, as the ledger would have it.
fn kept_of(j: &TrainJob) -> Option<Checkpoint> {
    Checkpoint::read(
        j.request.recipe.family.trainer(),
        &super::super::retry::work_dir(&j.run_dir),
        &AtomicBool::new(false),
    )
    .unwrap()
}

/// `j` as the failed run it would become: the checkpoint it would export.
fn retry_of(j: &TrainJob) -> TrainJob {
    let mut j = j.clone();
    j.export_only = Some(ExportRetry {
        checkpoint: super::super::retry::work_dir(&j.run_dir).join("run/weights/best.pt"),
        kept: kept_of(&j),
        train_seconds: Some(3600.0),
        device: "NVIDIA RTX".into(),
    });
    j
}

fn training_cmd(fake: &TrainFake) -> Cmd {
    fake.train_cmds
        .lock()
        .unwrap()
        .iter()
        .rfind(|c| !c.display().contains("--self-check"))
        .unwrap()
        .clone()
}

#[test]
fn a_failed_export_keeps_the_checkpoint_and_a_retry_makes_the_model() {
    let t = tmp("retry");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let work = j.run_dir.join("work");
    let fake = TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: ONNX Runtime and PyTorch disagree"],
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Train));
    assert!(e.message.contains("Retry export"), "{}", e.message);
    assert!(work.join("run/weights/best.pt").is_file(), "work is kept");
    assert!(!j.install_dir().join(format!("{}.onnx", j.name)).exists());
    assert!(j.run_dir.join("data/dataset.json").is_file());

    // A retry that fails again keeps it too.
    let again = retry_of(&j);
    let fake = TrainFake {
        checkpoint: true,
        retry_fails: true,
        ..TrainFake::new()
    };
    let (r, _) = run(&again, &fake, &NoHooks, &AtomicBool::new(false));
    assert!(r.unwrap_err().message.contains("Retry export"));
    assert!(work.join("run/weights/best.pt").is_file());

    // The retry that works: only the export ran, on the run's own dataset.
    let fake = TrainFake::new();
    let hooks = RecHooks::default();
    let (r, stages) = run(&again, &fake, &hooks, &AtomicBool::new(false));
    let out = r.unwrap();
    let cmd = training_cmd(&fake);
    assert_eq!(
        arg_after(&cmd, "--export-only").unwrap(),
        work.join("run/weights/best.pt")
    );
    assert!(arg_after(&cmd, "--weights").is_none());
    assert!(arg_after(&cmd, "--epochs").is_none());
    assert!(!stages.iter().any(|(s, _)| *s == TrainStage::Weights));
    assert!(!stages.iter().any(|(s, _)| *s == TrainStage::Dataset));
    assert!(out.output.onnx.is_file());
    assert_eq!(out.output.classes, ["cat", "raccoon"]);
    assert_eq!(out.output.device, "NVIDIA RTX");
    assert_eq!(out.output.train_seconds, 3600.0);
    assert!(
        out.output.heldout.is_some(),
        "the held-out set is still there"
    );
    assert_eq!(hooks.registered.lock().unwrap().len(), 1);
    assert_eq!(hooks.benched.lock().unwrap().len(), 1);
    assert!(!work.exists(), "a successful retry frees the work folder");
    let prov: Provenance =
        serde_json::from_slice(&std::fs::read(&out.output.provenance).unwrap()).unwrap();
    assert_eq!(prov.device, "NVIDIA RTX");
}

#[test]
fn a_finished_run_frees_its_work_and_a_cancelled_one_too() {
    let t = tmp("work-freed");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    assert!(!j.run_dir.join("work").exists());
    // --keep-work keeps it.
    let t = tmp("work-kept");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.keep_work = true;
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    assert!(j.run_dir.join("work/run/weights/best.pt").is_file());
    // Cancelled: the user gave it up. A cancelled retry keeps what the failed run left.
    let t = tmp("work-cancel");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        hang: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let run_dir = j.run_dir.clone();
    let id = svc.enqueue(j).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !run_dir.join("work/run/weights/best.pt").is_file() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(svc.cancel(&id));
    let r = svc.wait(&id, Duration::from_secs(10)).unwrap();
    assert_eq!(r.state, RunState::Cancelled);
    assert!(!run_dir.join("work").exists());
}

/// Audit 2026-11 (RA-072): a failed run (the trainer reaped) deletes the scratch no Retry export
/// reads (RF-DETR's dataset layout with its augmented copies, `last.ckpt`, the export's scratch)
/// and keeps the checkpoint, `training_config.json`, the trainer's logs and a transformers
/// `hf-best.tmp` (a retry's last fallback); the retry then still finds its checkpoint and makes
/// the model. `keep_work` keeps everything.
#[test]
fn a_failed_run_frees_its_scratch_and_keeps_what_a_retry_reads() {
    let t = tmp("failed-scratch");
    let j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        mps(),
        Platform::MACOS_ARM64,
    );
    let work = super::super::retry::work_dir(&j.run_dir);
    let fake = TrainFake {
        rfdetr_files: true,
        export_fails: vec!["RuntimeError: ONNX Runtime and PyTorch disagree"],
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert!(!e.cancelled);
    assert!(e.message.contains("Retry export"), "{}", e.message);
    for gone in [
        "rfdetr-data",
        "export",
        "rfdetr-export-weights",
        "rfdetr-out/last.ckpt",
    ] {
        assert!(!work.join(gone).exists(), "{gone} is scratch");
    }
    for kept in [
        "rfdetr-out/checkpoint_best_ema.pth",
        "rfdetr-out/training_config.json",
        "rfdetr-out/log.txt",
        "hf-best.tmp/model.safetensors",
        "hf-best.tmp/config.json",
    ] {
        assert!(work.join(kept).is_file(), "{kept} is kept");
    }
    assert!(j.run_dir.join("data/dataset.json").is_file());
    let ckpt = super::super::retry::best_checkpoint(catalog::Trainer::RfDetr, &work).unwrap();
    assert_eq!(ckpt, work.join("rfdetr-out/checkpoint_best_ema.pth"));
    // The note's size is what is left: the checkpoint, its config and logs, hf-best.tmp.
    assert!(
        e.message
            .contains(&catalog::format_size(super::super::retry::disk_use(&work))),
        "{}",
        e.message
    );

    // The retry exports that checkpoint and makes the model.
    let mut again = j.clone();
    again.export_only = Some(ExportRetry {
        checkpoint: ckpt.clone(),
        kept: kept_of(&j),
        train_seconds: None,
        device: "mps".into(),
    });
    let fake = TrainFake::new();
    let (r, _) = run(&again, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    assert_eq!(
        arg_after(&training_cmd(&fake), "--export-only").unwrap(),
        ckpt
    );

    // --keep-work: nothing goes.
    let t = tmp("failed-scratch-kept");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        mps(),
        Platform::MACOS_ARM64,
    );
    j.keep_work = true;
    let work = super::super::retry::work_dir(&j.run_dir);
    let fake = TrainFake {
        rfdetr_files: true,
        fail_lines: vec!["RuntimeError: CUDA error: an illegal memory access"],
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    assert!(!r.unwrap_err().cancelled);
    for (f, _) in RFDETR_FILES {
        assert!(work.join(f).is_file(), "{f} kept with keep_work");
    }
}

/// Audit 2026-11 (RA-070): a run that ended Done or Cancelled keeps the last
/// [`service::FINISHED_LOG_TAIL`] lines of its log on its record (in memory and in `runs.json`;
/// the full log is `train.log`); a failed run keeps the 60 its row shows.
#[test]
fn a_finished_run_keeps_a_short_log_tail_and_a_failed_one_the_long_one() {
    let t = tmp("log-tail");
    for (tag, fail_lines, state, kept) in [
        ("done", vec![], RunState::Done, service::FINISHED_LOG_TAIL),
        (
            "failed",
            vec!["RuntimeError: CUDA error: an illegal memory access"],
            RunState::Failed,
            60,
        ),
    ] {
        let store = t.0.join(tag).join("runs.json");
        let fake = Arc::new(TrainFake {
            extra_lines: 100,
            fail_lines,
            ..TrainFake::new()
        });
        let s = TrainingService::start(fake.clone(), fake, Arc::new(NoHooks), Some(store.clone()));
        // A root each: the done run's model would refuse its name to the next.
        let mut j = job(
            &t.0.join(tag),
            TrainFamily::Yolo26,
            "n",
            mps(),
            Platform::MACOS_ARM64,
        );
        j.run_dir = t.0.join(tag).join("run");
        let id = s.enqueue(j).unwrap();
        let r = s.wait(&id, Duration::from_secs(30)).unwrap();
        assert_eq!(r.state, state, "{}", r.describe());
        assert_eq!(r.log.len(), kept, "{tag}");
        assert!(
            !r.log.iter().any(|l| l == "trainer line 0"),
            "{tag}: the oldest lines go first"
        );
        // The save follows the in-memory change: wait for it.
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let back = service::load_records(&store);
            let saved = back.iter().find(|x| x.id == id).map(|x| x.log.clone());
            if saved.as_ref() == Some(&r.log) {
                break;
            }
            assert!(Instant::now() < deadline, "{tag}: saved {saved:?}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

/// The service's stop is no cancel: the running run's tree is stopped, but the run keeps its
/// checkpoint and is recorded as interrupted with Retry export open (the words a restart gives a
/// run a crash left busy), and the queued run is written as interrupted too.
#[test]
fn a_run_stopped_for_exit_keeps_its_checkpoint_and_can_be_retried() {
    let t = tmp("exit");
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("training/a");
    let mut b = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("training/b");
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        hang: true,
        ..TrainFake::new()
    });
    let store = t.0.join("runs.json");
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    let run_dir = a.run_dir.clone();
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !run_dir.join("work/run/weights/best.pt").is_file() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(svc.stop_for_exit(Instant::now() + Duration::from_secs(10)));
    let r = svc.get(&ida).unwrap();
    assert_eq!(r.state, RunState::Failed, "{}", r.describe());
    assert_eq!(r.stage, Some(TrainStage::Train));
    let e = r.error.clone().unwrap();
    assert!(e.starts_with("interrupted: the service stopped"), "{e}");
    assert!(e.contains("Retry export"), "{e}");
    assert!(
        run_dir.join("work/run/weights/best.pt").is_file(),
        "the checkpoint stays"
    );
    assert!(super::super::retry::retry_checkpoint(&r).is_ok());
    let queued = svc.get(&idb).unwrap();
    assert_eq!(queued.state, RunState::Failed);
    assert_eq!(queued.error.as_deref(), Some(e.as_str()));
    let trained = fake.train_cmds.lock().unwrap().len();
    // Saved like that; read back after a restart it stays as it is.
    let back = service::load_records(&store);
    let saved = back.iter().find(|x| x.id == ida).unwrap();
    assert_eq!(saved.state, RunState::Failed);
    assert_eq!(saved.error.as_deref(), Some(e.as_str()));
    assert!(!svc.busy());
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(
        fake.train_cmds.lock().unwrap().len(),
        trained,
        "b never ran"
    );
}

/// A run whose message finds no thread fails at once (never stays queued, which would keep the
/// queue busy); a retry that cannot reach it goes back to the failure it came from.
#[test]
fn a_run_that_finds_no_thread_fails_and_a_retry_goes_back_to_its_failure() {
    let t = tmp("gone");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = t.0.join("training").join(&j.id);
    // A run the ledger has as failed with this checkpoint: the retry gets as far as the thread.
    let weights = j.run_dir.join("work/run/weights");
    std::fs::create_dir_all(&weights).unwrap();
    std::fs::write(weights.join("best.pt"), b"w").unwrap();
    let (ledger, folder) = (Ledger::in_root(&t.0), t.0.join("training"));
    assert!(ledger.open(&j.id, &folder, TrainFamily::Yolo26).unwrap());
    assert!(ledger.fail(&j.id, &folder, kept_of(&j)).unwrap());
    let fake = Arc::new(TrainFake::new());
    let svc =
        TrainingService::start_with(fake.clone(), fake.clone(), Arc::new(NoHooks), None, ledger);
    svc.end_thread_only();
    let id = j.id.clone();
    let e = svc.enqueue(j.clone()).unwrap_err();
    assert!(e.contains("never ran"), "{e}");
    let failed = svc.get(&id).unwrap();
    assert_eq!(failed.state, RunState::Failed);
    assert_eq!(failed.error.as_deref(), Some(e.as_str()));
    assert!(failed.finished.is_some());
    assert!(!svc.busy());
    let e = svc.enqueue_retry(retry_of(&j)).unwrap_err();
    assert!(e.contains("never ran"), "{e}");
    let back = svc.get(&id).unwrap();
    assert_eq!(back.state, RunState::Failed);
    assert!(!back.retrying);
    assert_eq!(back.error, failed.error);
    assert_eq!(back.finished, failed.finished);
    assert!(!svc.busy());
}

/// Hooks whose register panics the first time (a bug in the caller's code).
#[derive(Default)]
struct PanicOnce {
    calls: std::sync::atomic::AtomicUsize,
}

impl Hooks for PanicOnce {
    fn register(&self, out: &TrainOutput) -> Result<String> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            panic!("register broke");
        }
        Ok(format!("{} registered", out.name))
    }
    fn benchmark(
        &self,
        _: &TrainOutput,
        _: &[String],
        _: &[String],
        _: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        Ok(None)
    }
}

/// A panic inside a run fails that run in its stage with the message, keeps its files, and the
/// queue runs the next one.
#[test]
fn a_run_that_panics_fails_in_its_stage_and_the_next_one_runs() {
    let t = tmp("panic");
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("training/a");
    let mut b = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("training/b");
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(PanicOnce::default()),
        None,
    );
    let run_dir = a.run_dir.clone();
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    let r = svc.wait(&ida, Duration::from_secs(20)).unwrap();
    assert_eq!(r.state, RunState::Failed, "{}", r.describe());
    assert_eq!(r.stage, Some(TrainStage::Register));
    let e = r.error.unwrap();
    assert!(e.starts_with("internal error: register broke."), "{e}");
    assert!(
        run_dir.join("work/run/weights/best.pt").is_file(),
        "its files are kept"
    );
    let r = svc.wait(&idb, Duration::from_secs(20)).unwrap();
    assert_eq!(r.state, RunState::Done, "{:?}", r.error);
    assert!(!svc.busy());
    svc.shutdown();
}

#[test]
fn a_retry_cancelled_goes_back_to_the_failure_with_its_checkpoint() {
    let t = tmp("retry-svc");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = t.0.join("training").join(&j.id);
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    });
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let again = retry_of(&j);
    let id = svc.enqueue(j).unwrap();
    let first = svc.wait(&id, Duration::from_secs(20)).unwrap();
    assert_eq!(first.state, RunState::Failed);
    assert!(first.dataset.as_ref().is_some_and(|d| d.train_images > 0));
    let ckpt = super::super::retry::retry_checkpoint(&first).unwrap();
    assert!(ckpt.ends_with("run/weights/best.pt"));
    // Only a failed run; not one that is waiting.
    svc.enqueue_retry(again.clone()).unwrap();
    assert!(svc.enqueue_retry(again.clone()).is_err());
    assert!(svc.finish(&id).is_err());
    let done = svc.wait(&id, Duration::from_secs(20)).unwrap();
    assert_eq!(done.state, RunState::Done, "{:?}", done.error);
    assert!(!done.retrying);
    assert_eq!(done.error, None);
    assert!(!done.run_dir.join("work").exists());
    assert_eq!(
        super::super::retry::retry_checkpoint(&done).unwrap_err(),
        format!(
            "run {id} is {}; only a failed run can export again",
            done.describe()
        )
    );

    // A cancelled retry: back to failed, checkpoint there, ready for another.
    let t = tmp("retry-cancel");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = t.0.join("training").join(&j.id);
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    });
    let ledger = || Ledger::in_root(&t.0);
    let svc = TrainingService::start_with(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        None,
        ledger(),
    );
    let again = retry_of(&j);
    let id = svc.enqueue(j).unwrap();
    assert_eq!(
        svc.wait(&id, Duration::from_secs(20)).unwrap().state,
        RunState::Failed
    );
    let hang = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let svc2 = TrainingService::start_with(
        hang.clone(),
        hang.clone(),
        Arc::new(NoHooks),
        None,
        ledger(),
    );
    // The record moves with the store in real use; here a second queue gets the same run.
    let mut rec = svc.get(&id).unwrap();
    rec.state = RunState::Failed;
    let store = t.0.join("training/runs.json");
    std::fs::write(&store, serde_json::to_vec(&vec![rec]).unwrap()).unwrap();
    svc2.set_store(&store).unwrap();
    svc2.enqueue_retry(again).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while hang
        .train_cmds
        .lock()
        .unwrap()
        .iter()
        .all(|c| arg_after(c, "--export-only").is_none())
    {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(svc2.cancel(&id));
    let r = svc2.wait(&id, Duration::from_secs(10)).unwrap();
    assert_eq!(r.state, RunState::Failed);
    assert!(!r.retrying);
    assert!(super::super::retry::retry_checkpoint(&r).is_ok());
}

#[test]
fn out_of_memory_never_restarts_over_a_finished_training_or_many_epochs() {
    // The export ran out of system memory after training: no restart, the checkpoint stays.
    let t = tmp("oom-export");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", cuda(), Platform::LINUX_X64);
    j.workers = Workers::Fixed(5);
    let fake = TrainFake {
        cuda: true,
        mps: false,
        checkpoint: true,
        export_fails: vec!["RuntimeError: DefaultCPUAllocator: not enough memory"],
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(train_workers(&fake), [5], "not restarted");
    assert!(e.message.contains("Retry export"), "{}", e.message);
    assert!(j.run_dir.join("work/run/weights/best.pt").is_file());

    // The GPU, late in training, with a checkpoint: no restart, as before, and it stays.
    let t = tmp("oom-gpu-late");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", cuda(), Platform::LINUX_X64);
    j.request.recipe.batch = 16;
    let fake = TrainFake {
        cuda: true,
        mps: false,
        checkpoint: true,
        oom_above: Some(4),
        oom_epochs: OOM_RETRY_EPOCHS as u32,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    assert!(r.unwrap_err().message.contains("Retry export"));
    assert_eq!(train_batches(&fake), [16]);
    assert!(j.run_dir.join("work/run/weights/best.pt").is_file());

    // Early, nothing worth keeping: the restart at half the batch still happens.
    let t = tmp("oom-early");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", cuda(), Platform::LINUX_X64);
    j.request.recipe.batch = 16;
    let fake = TrainFake {
        cuda: true,
        mps: false,
        checkpoint: true,
        oom_above: Some(8),
        oom_epochs: OOM_RETRY_EPOCHS as u32 - 1,
        ..TrainFake::new()
    };
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    assert_eq!(train_batches(&fake), [16, 8]);
}

#[test]
fn a_run_refuses_a_dataset_without_held_out_frames() {
    let t = tmp("no-heldout");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.request.scene = SceneFilter::ALL_SCENES;
    // One frame of your own holds nothing out (a single frame cannot be split) but trains.
    let exp = t.0.join("one");
    std::fs::create_dir_all(&exp).unwrap();
    std::fs::write(exp.join("classes.txt"), "cat\n").unwrap();
    jpg(&exp.join("images/ir.yard.2026-10-01.a.jpg"));
    std::fs::create_dir_all(exp.join("labels")).unwrap();
    std::fs::write(
        exp.join("labels/ir.yard.2026-10-01.a.txt"),
        "0 0.5 0.5 0.2 0.2\n",
    )
    .unwrap();
    j.request.datasets = vec![exp];
    let fake = TrainFake::new();
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Dataset));
    assert!(
        e.message.contains("No frame can be held out"),
        "{}",
        e.message
    );
    assert!(e.message.contains("review more frames"), "{}", e.message);
    assert!(!j.run_dir.join("data").exists(), "nothing was written");
}

#[test]
fn remove_with_files_deletes_only_after_its_checks() {
    let t = tmp("remove-files");
    let root = t.0.join("training");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    });
    j.run_dir = root.join(&j.id);
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let id = svc.enqueue(j).unwrap();
    let r = svc.wait(&id, Duration::from_secs(20)).unwrap();
    assert_eq!(r.state, RunState::Failed);
    assert!(super::super::retry::disk_use(&r.run_dir) >= 2048);
    // The check refuses: nothing gone, the run stays listed.
    let e = svc
        .remove_with_files(&id, |r| {
            super::super::retry::delete_run_files(&r.run_dir, "other", &root)
        })
        .unwrap_err();
    assert!(e.contains("stays in the list"), "{e}");
    assert!(r.run_dir.is_dir());
    assert!(svc.get(&id).is_some());
    assert!(svc.remove_with_files("nope", |_| Ok(())).is_err());
    svc.remove_with_files(&id, |r| {
        super::super::retry::delete_run_files(&r.run_dir, &r.id, &root)
    })
    .unwrap();
    assert!(!r.run_dir.exists());
    assert!(svc.get(&id).is_none());
}

/// [`Hooks::register`] failing as a `save_config` on a full disk does.
struct RegisterFails;

impl Hooks for RegisterFails {
    fn register(&self, _: &TrainOutput) -> Result<String> {
        bail!("writing config: no space left on device")
    }
    fn benchmark(
        &self,
        _: &TrainOutput,
        _: &[String],
        _: &[String],
        _: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        panic!("a model that is not registered is not benchmarked")
    }
}

#[test]
fn a_failed_register_keeps_the_output_and_the_checkpoints() {
    let t = tmp("register-fails");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let work = j.run_dir.join("work");
    let store = t.0.join("training").join("runs.json");
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(RegisterFails),
        Some(store.clone()),
    );
    let id = svc.enqueue(j).unwrap();
    let r = svc.wait(&id, Duration::from_secs(30)).unwrap();
    svc.shutdown();
    assert_eq!(r.state, RunState::Failed, "{}", r.describe());
    assert_eq!(r.stage, Some(TrainStage::Register));
    let o = r.output.as_ref().expect("the installed model is on record");
    assert!(o.onnx.is_file());
    let text = r.describe();
    assert!(text.contains("no space left"), "{text}");
    assert!(text.contains(&o.onnx.display().to_string()), "{text}");
    assert!(text.contains("Add a model by path"), "{text}");
    assert!(!text.contains("Retry export"), "nothing to export: {text}");
    assert!(work.join("run/weights/best.pt").is_file(), "work is kept");
    // On disk at once, so a crash right after the install cannot lose it either.
    let saved = service::load_records(&store);
    assert_eq!(saved[0].output.as_ref(), Some(o));
}

#[test]
fn a_cancel_right_after_the_install_keeps_the_model_on_record() {
    let t = tmp("cancel-installed");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    };
    let cancel = AtomicBool::new(false);
    let hooks = RecHooks::default();
    let mut recorded = None;
    let r = run_training(
        &j,
        &fake,
        &fake,
        &hooks,
        &mut |p| match p {
            TrainReport::Installed(o) => recorded = Some(o.clone()),
            TrainReport::Stage {
                stage: TrainStage::Install,
                percent: 100,
                ..
            } => cancel.store(true, Ordering::Relaxed),
            _ => {}
        },
        &cancel,
    );
    assert!(r.unwrap_err().cancelled);
    assert!(hooks.registered.lock().unwrap().is_empty());
    let o = recorded.expect("reported before the cancel could land");
    assert_eq!(o.onnx, j.install_dir().join(format!("{}.onnx", j.name)));
    assert!(o.onnx.is_file());
    assert!(
        j.run_dir.join("work/run/weights/best.pt").is_file(),
        "a run not registered keeps its work"
    );
}

#[test]
fn a_copy_never_writes_under_the_final_name() {
    let t = tmp("copy");
    // No such file: the rename fails, as across volumes, and the copy seam runs.
    let from = t.0.join("staging").join("m.onnx");
    let to = t.0.join("models").join("m.onnx");
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    let copied_to = Mutex::new(None);
    // Dies half way, as a crash or a full disk does: what it wrote must not look like the model.
    let dying = |_: &Path, dst: &Path| -> std::io::Result<u64> {
        *copied_to.lock().unwrap() = Some(dst.to_path_buf());
        std::fs::write(dst, b"half a model")?;
        assert!(!to.exists(), "a crash here leaves {} partial", to.display());
        Err(std::io::Error::other("no space left on device"))
    };
    let e = format!("{:#}", move_file(&from, &to, dying).unwrap_err());
    assert!(e.contains("no space left"), "{e}");
    let dst = copied_to.lock().unwrap().clone().unwrap();
    assert_eq!(
        dst.parent(),
        to.parent(),
        "same folder: the rename is atomic"
    );
    assert_eq!(
        std::fs::read_dir(to.parent().unwrap()).unwrap().count(),
        0,
        "a failed copy leaves nothing"
    );
}

#[test]
fn a_copy_lands_under_the_final_name_complete() {
    let t = tmp("copy-ok");
    let to = t.0.join("m.onnx");
    let copy = |_: &Path, dst: &Path| -> std::io::Result<u64> {
        assert_ne!(dst, to);
        std::fs::write(dst, b"the whole model")?;
        Ok(15)
    };
    move_file(&t.0.join("no-such-file"), &to, copy).unwrap();
    assert_eq!(std::fs::read(&to).unwrap(), b"the whole model");
    assert_eq!(std::fs::read_dir(&t.0).unwrap().count(), 1, "no temporary");
    // On one volume it is a plain rename, and the copy never runs.
    let moved = t.0.join("moved.onnx");
    let never = |_: &Path, _: &Path| -> std::io::Result<u64> { panic!("renamed") };
    move_file(&to, &moved, never).unwrap();
    assert!(moved.is_file() && !to.exists());
}

/// A failed or cancelled run can hold a model nobody can reach any other way: the text says where
/// it is, whatever the record went through.
#[test]
fn the_record_of_an_unregistered_model_says_what_to_do() {
    let t = tmp("record-text");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let store = t.0.join("runs.json");
    let fake = Arc::new(TrainFake::new());
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    let id = svc.enqueue(j).unwrap();
    let mut rec = svc.wait(&id, Duration::from_secs(30)).unwrap();
    svc.shutdown();
    assert_eq!(rec.state, RunState::Done, "{}", rec.describe());
    let onnx = rec.output.as_ref().unwrap().onnx.display().to_string();

    // Cancelled before register, then after it.
    rec.state = RunState::Cancelled;
    rec.registered = None;
    let text = rec.describe();
    assert!(
        text.contains(&onnx) && text.contains("Add a model by path"),
        "{text}"
    );
    rec.registered = Some("added".into());
    let text = rec.describe();
    assert!(text.contains("is in the config"), "{text}");

    // Interrupted at each of those points, and before the install.
    let reload = |r: &service::RunRecord| {
        let mut r = r.clone();
        r.state = RunState::Running;
        std::fs::write(&store, serde_json::to_vec(&vec![r]).unwrap()).unwrap();
        service::load_records(&store).remove(0).error.unwrap()
    };
    assert!(reload(&rec).contains("only its benchmark"));
    rec.registered = None;
    let text = reload(&rec);
    assert!(
        text.contains(&onnx) && text.contains("Add a model by path"),
        "{text}"
    );
    rec.output = None;
    assert!(reload(&rec).contains("Retry export"));
}

/// A cancel past the register stops the benchmark and nothing else. For a retry that means there
/// is no failure left to go back to.
#[test]
fn a_cancel_during_the_benchmark_keeps_the_registered_model() {
    struct CancelledBench(Arc<Mutex<Option<String>>>);
    impl Hooks for CancelledBench {
        fn register(&self, _: &TrainOutput) -> Result<String> {
            Ok("added to the config".into())
        }
        fn benchmark(
            &self,
            _: &TrainOutput,
            _: &[String],
            _: &[String],
            _: &AtomicBool,
        ) -> Result<Option<BenchSummary>> {
            *self.0.lock().unwrap() = Some("benchmark".into());
            Err(anyhow!(Cancelled))
        }
    }
    let t = tmp("cancel-bench");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let run_dir = j.run_dir.clone();
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    });
    let hooks = CancelledBench(Arc::default());
    let seen = hooks.0.clone();
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(hooks), None);
    let id = svc.enqueue(j).unwrap();
    let r = svc.wait(&id, Duration::from_secs(30)).unwrap();
    assert!(seen.lock().unwrap().is_some());
    assert_eq!(r.state, RunState::Cancelled, "{}", r.describe());
    assert!(r.output.is_some());
    assert_eq!(r.registered.as_deref(), Some("added to the config"));
    assert!(
        r.describe().contains("is in the config"),
        "{}",
        r.describe()
    );
    assert!(
        !run_dir.join("work").exists(),
        "registered: its work is done"
    );
    svc.shutdown();

    let t = tmp("cancel-bench-retry");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = t.0.join("training").join(&j.id);
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    });
    let hooks = CancelledBench(Arc::default());
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(hooks), None);
    let again = retry_of(&j);
    let id = svc.enqueue(j).unwrap();
    assert_eq!(
        svc.wait(&id, Duration::from_secs(30)).unwrap().state,
        RunState::Failed
    );
    svc.enqueue_retry(again).unwrap();
    let r = svc.wait(&id, Duration::from_secs(30)).unwrap();
    svc.shutdown();
    assert_eq!(r.state, RunState::Cancelled, "{}", r.describe());
    assert!(r.output.is_some());
    assert!(!r.retrying);
}

/// The memory commit check before a run's first process (this box: 5 GB free, no growth on C:,
/// 8 GB + 1 GB spare needed): refused before any command (no uv, no Python), the queue's record
/// kept with the error; with Start anyway it trains and says so in train.log; a fixed
/// `training.workers` counts its workers; an export retry is not checked.
#[test]
fn a_run_short_of_commit_is_refused_before_the_trainer_and_its_record_is_kept() {
    use crate::training::commit::tests::this_box;
    use crate::training::commit::{OVERRIDDEN_PREFIX, OVERRIDE_HINT};
    let t = tmp("commit");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.headroom = || Some(this_box());
    let fake = TrainFake::new();
    let (r, stages) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert!(
        e.message.starts_with(
            "this training run needs about 9.0 GB of memory commit (the training process 8.0 GB, \
             1.0 GB kept spare); 5.0 GB is free and the paging file on C: can grow only while 16 \
             GB stays free there (15.2 GB free now)."
        ),
        "{}",
        e.message
    );
    assert!(e.message.ends_with(OVERRIDE_HINT), "{}", e.message);
    assert!(stages.is_empty(), "no stage entered: {stages:?}");
    assert!(fake.train_cmds.lock().unwrap().is_empty());
    assert!(fake.inner.cmds().is_empty(), "{:?}", fake.inner.cmds());

    // Through the queue: the run fails with the message and its record stays.
    let t2 = tmp("commit-svc");
    let mut j2 = job(
        &t2.0,
        TrainFamily::Yolo26,
        "n",
        mps(),
        Platform::MACOS_ARM64,
    );
    j2.headroom = || Some(this_box());
    let fake2 = Arc::new(TrainFake::new());
    let svc = TrainingService::start(fake2.clone(), fake2.clone(), Arc::new(NoHooks), None);
    let id = svc.enqueue(j2).unwrap();
    let rec = svc.wait(&id, Duration::from_secs(20)).unwrap();
    assert_eq!(rec.state, RunState::Failed);
    assert!(
        rec.error
            .as_deref()
            .is_some_and(|m| m.starts_with("this training run needs about 9.0 GB")),
        "{:?}",
        rec.error
    );
    assert!(
        svc.records().iter().any(|r| r.id == id),
        "the record is kept"
    );
    assert!(fake2.train_cmds.lock().unwrap().is_empty());

    // Start anyway: it trains, and train.log has the warning with the same numbers.
    j.request.ignore_memory_check = true;
    let (r, _) = run(&j, &fake, &NoHooks, &AtomicBool::new(false));
    r.unwrap();
    assert!(!fake.train_cmds.lock().unwrap().is_empty());
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    let warned: Vec<&str> = log
        .lines()
        .filter(|l| l.starts_with(OVERRIDDEN_PREFIX))
        .collect();
    assert_eq!(warned.len(), 1, "{log}");
    assert!(
        warned[0].contains("this training run needs about 9.0 GB of memory commit"),
        "{}",
        warned[0]
    );

    // Forced workers add theirs: 2 x 3 loaders (Ultralytics) x 1.37 GB.
    let n = crate::training::trainer_commit_need(TrainFamily::Yolo26, Workers::Fixed(2));
    assert_eq!(
        n.bytes,
        crate::training::MAIN_COMMIT_RESERVE_BYTES + 6 * crate::training::WORKER_COMMIT_BYTES
    );
    assert_eq!(
        n.detail,
        "the training process 8.0 GB + 2 data loader workers 8.2 GB (training.workers)"
    );
    assert!(n.lighter.unwrap().contains("remove training.workers"));
    let auto = crate::training::trainer_commit_need(TrainFamily::Rfdetr, Workers::Auto);
    assert_eq!(
        (auto.bytes, auto.lighter),
        (crate::training::MAIN_COMMIT_RESERVE_BYTES, None)
    );

    // An export retry trains nothing: not checked, whatever the reading.
    let mut retry = retry_of(&j);
    retry.headroom = || Some(this_box());
    retry.request.ignore_memory_check = false;
    let (r, _) = run(&retry, &fake, &NoHooks, &AtomicBool::new(false));
    if let Err(e) = r {
        assert!(!e.message.contains("memory commit"), "{}", e.message);
    }
}

#[test]
fn the_seeds_of_a_group_link_the_first_seeds_dataset_and_other_groups_do_not() {
    let t = tmp("seed-reuse");
    let fake = Arc::new(TrainFake::new());
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(t.0.join("runs.json")),
    );
    let mut ids = Vec::new();
    for (i, group) in [(0, "cmp-a"), (1, "cmp-a"), (2, "cmp-b")] {
        let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
        j.name = format!("night-yolo26n-s{i}");
        j.run_dir = t.0.join("training").join(format!("seed{i}"));
        j.request.compare_group = Some(group.into());
        j.request.train_seed = Some(i);
        ids.push((
            svc.enqueue(j).unwrap(),
            t.0.join("training").join(format!("seed{i}")),
        ));
    }
    let log = |dir: &Path| std::fs::read_to_string(dir.join(LOG_FILE)).unwrap();
    for (id, _) in &ids {
        let r = svc.wait(id, Duration::from_secs(60)).unwrap();
        assert_eq!(r.state, RunState::Done, "{:?}", r.error);
    }
    assert!(
        !log(&ids[0].1).contains("hard-linked"),
        "the first seed writes its own"
    );
    let second = log(&ids[1].1);
    assert!(
        second.contains("hard-linked from the identical dataset of")
            && second.contains(&ids[0].1.join("data").display().to_string()),
        "{second}"
    );
    assert!(
        !log(&ids[2].1).contains("hard-linked"),
        "another group lends nothing"
    );
    // The same dataset either way.
    let lists = |d: &Path| {
        ["train.txt", "valid.txt", "classes.txt", "train.coco.json"]
            .map(|f| std::fs::read(d.join("data").join(f)).unwrap())
    };
    assert_eq!(lists(&ids[0].1), lists(&ids[1].1));
    svc.shutdown();
}

/// A run may link its images to an earlier run's, which then frees less: once its dataset is prepared,
/// the kept sizes of the runs are measured again.
#[test]
fn a_prepared_dataset_forgets_the_sizes_of_the_other_runs() {
    use crate::training::retry::{disk_use, sizes::PageSizes};
    let t = tmp("prepared-sizes");
    let fake = Arc::new(TrainFake::new());
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let train = |id: &str| {
        let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
        j.id = id.into();
        j.name = format!("night-yolo26n-{id}");
        j.run_dir = t.0.join("training").join(id);
        let id = svc.enqueue(j).unwrap();
        let r = svc.wait(&id, Duration::from_secs(60)).unwrap();
        assert_eq!(r.state, RunState::Done, "{:?}", r.error);
        r
    };
    let first = train("first");
    let size = || PageSizes::for_page().of(&first).unwrap().total;
    let before = size();
    std::fs::write(first.run_dir.join("more.bin"), [0u8; 5000]).unwrap();
    train("second");
    assert_eq!(size(), before + 5000);
    assert_eq!(size(), disk_use(&first.run_dir));
    svc.shutdown();
}

/// An automatic count learns from the job's earlier runs of this machine and recipe: 1 worker was
/// no faster than 0, so 0 (whatever the limit of the machine running the test), and the log says
/// why. The run's own record gets its resources with the limit it started under.
#[test]
fn an_automatic_count_learns_from_earlier_runs() {
    use crate::training::workers::{Machine, RunResources};
    let t = tmp("learned-workers");
    let mut j = job(
        &t.0,
        TrainFamily::Rfdetr,
        "nano",
        cuda(),
        Platform::LINUX_X64,
    );
    j.workers = Workers::Auto;
    let past = |created: &str, workers: u32, img_s: f64| -> service::RunRecord {
        let mut r: service::RunRecord = serde_json::from_value(serde_json::json!({
            "id": created, "name": "x", "created": created,
            "request": {"recipe": j.request.recipe, "datasets": []},
            "device": "cuda", "state": "done", "stage": null, "step": 8, "steps": 8,
            "percent": 100, "detail": "", "run_dir": "/tmp/x"
        }))
        .unwrap();
        r.resources = Some(RunResources {
            workers,
            loaders: 2,
            machine: Machine::now(&j.accelerator),
            img_s: Some(img_s),
            data_wait: Some(0.3),
            ..RunResources::default()
        });
        r
    };
    j.past_runs = vec![
        past("2026-11-10T00:00:00Z", 0, 10.0),
        past("2026-11-11T00:00:00Z", 1, 10.1),
    ];
    let fake = TrainFake {
        cuda: true,
        mps: false,
        ..TrainFake::new()
    };
    let mut resources = Vec::new();
    let r = run_training(
        &j,
        &fake,
        &fake,
        &NoHooks,
        &mut |p| {
            if let TrainReport::Resources(x) = p {
                resources.push(x.clone());
            }
        },
        &AtomicBool::new(false),
    );
    r.unwrap();
    assert_eq!(train_workers(&fake), [0]);
    let log = std::fs::read_to_string(j.run_dir.join(LOG_FILE)).unwrap();
    assert!(
        log.contains(
            "# data loader workers: 0 (learned on this machine: 1 was no faster than 0; limits \
             allow "
        ),
        "{log}"
    );
    assert!(
        log.contains("# resources: 0 data loader workers (0 processes)"),
        "{log}"
    );
    let [res] = &resources[..] else {
        panic!("{resources:?}")
    };
    assert!(!res.forced);
    assert!(res.limit.is_some());
    assert_eq!(res.host_oom, None);
}

/// The queue stores each run's resources on its record and hands the next automatic run the
/// records that have them: the second run's log says it found a run (with no finished epoch
/// measured) rather than none.
#[test]
fn the_queue_records_resources_and_passes_them_on() {
    let t = tmp("queue-resources");
    let fake = Arc::new(TrainFake::new());
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(t.0.join("runs.json")),
    );
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("a");
    a.workers = Workers::Auto;
    let mut b = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    b.run_dir = t.0.join("b");
    b.name = "second".into();
    b.workers = Workers::Auto;
    let ida = svc.enqueue(a).unwrap();
    let idb = svc.enqueue(b).unwrap();
    let ra = svc.wait(&ida, Duration::from_secs(30)).unwrap();
    let rb = svc.wait(&idb, Duration::from_secs(30)).unwrap();
    svc.shutdown();
    assert_eq!(ra.state, RunState::Done, "{}", ra.describe());
    assert_eq!(rb.state, RunState::Done, "{}", rb.describe());
    let res = ra.resources.expect("the first run's resources");
    assert!(
        !res.forced && res.limit.is_some() && res.samples >= 1,
        "{res:?}"
    );
    // On disk too.
    let stored = service::load_records(&t.0.join("runs.json"));
    assert!(stored.iter().all(|r| r.resources.is_some()), "{stored:?}");
    let log_a = std::fs::read_to_string(t.0.join("a").join(LOG_FILE)).unwrap();
    assert!(
        log_a.contains("(nothing learned on this machine yet; limits allow "),
        "{log_a}"
    );
    let log_b = std::fs::read_to_string(t.0.join("b").join(LOG_FILE)).unwrap();
    assert!(
        log_b.contains("(nothing measured on this machine yet (no finished epoch); limits allow "),
        "{log_b}"
    );
}

/// RA-051: a run whose busy marker another process holds (a `train` command training it, as an
/// open handle of its marker here) is neither removed with its files, nor retried, nor has its
/// export removed, whatever its record says; once the marker is free they work again. A second
/// queue on the folder (a guest) refuses every job, and writes nothing.
#[test]
fn a_run_another_process_trains_keeps_its_folder_and_export() {
    let t = tmp("run-marker");
    let root = t.0.join("training");
    let store = root.join(service::RUNS_FILE);
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = root.join(&j.id);
    let exp = root.join("exports").join("e1");
    std::fs::create_dir_all(&exp).unwrap();
    export(&exp);
    j.request.datasets = vec![exp.clone()];
    let fake = Arc::new(TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    });
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    let id = svc.enqueue(j.clone()).unwrap();
    let r = svc.wait(&id, Duration::from_secs(20)).unwrap();
    assert_eq!(r.state, RunState::Failed);
    let marker = crate::storage::busy::marker_of(&r.run_dir);
    assert!(!marker.exists(), "an orderly end deletes the run's marker");
    // `wait` answers on the change in memory; the save follows.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while service::load_bare_records(&store)[0].state != RunState::Failed {
        assert!(
            std::time::Instant::now() < deadline,
            "the failure was never saved"
        );
        std::thread::sleep(Duration::from_millis(5));
    }

    // A second queue on the folder is a guest: it refuses and writes nothing.
    let saved = std::fs::read(&store).unwrap();
    let guest = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    assert!(guest.foreign_owner());
    assert_eq!(guest.records(), svc.records());
    let mut other = job(&t.0, TrainFamily::Yolo26, "s", mps(), Platform::MACOS_ARM64);
    other.run_dir = root.join(&other.id);
    for e in [
        guest.enqueue(other).unwrap_err(),
        guest.enqueue_retry(retry_of(&j)).unwrap_err(),
        guest.remove_with_files(&id, |_| Ok(())).unwrap_err(),
        guest.remove(&id).unwrap_err(),
    ] {
        assert!(
            e.starts_with(
                "another blue-onyx-prism process (a `train` command) is using the training folder"
            ),
            "{e}"
        );
    }
    drop(guest);
    assert_eq!(std::fs::read(&store).unwrap(), saved);
    assert!(r.run_dir.is_dir());

    // Another process trains the run now.
    let held = crate::storage::Busy::hold(&r.run_dir);
    let e = svc
        .remove_with_files(&id, |_| panic!("nothing is deleted"))
        .unwrap_err();
    assert!(
        e.starts_with("a training in another process is using run"),
        "{e}"
    );
    assert!(r.run_dir.is_dir());
    let e = svc.enqueue_retry(retry_of(&j)).unwrap_err();
    assert!(
        e.starts_with("a training in another process is using run"),
        "{e}"
    );
    assert_eq!(svc.get(&id).unwrap().state, RunState::Failed);
    let e = crate::storage::sweep::remove_export(&root, "e1", &svc.records(), &[])
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("a training in another process (run"), "{e}");
    assert!(exp.join("classes.txt").is_file());
    drop(held);

    // Free again: the export goes, and so does the run with its files.
    crate::storage::sweep::remove_export(&root, "e1", &svc.records(), &[]).unwrap();
    assert!(!exp.exists());
    svc.remove_with_files(&id, |r| {
        super::super::retry::delete_run_files(&r.run_dir, &r.id, &root)
    })
    .unwrap();
    assert!(!r.run_dir.exists());
    svc.shutdown();
}

/// RA-051 / quality extra 22: busy records of runs whose markers say live (another process),
/// crashed (a marker left unlocked) or nothing. A reader keeps a live run running and shows the
/// others interrupted (none at all while a queue owns the folder), writing nothing; the sweep
/// never takes a run's marker for a work folder; the owner's open fails the live one with
/// [`service::STILL_RUNNING`] and interrupts the others, deleting the crash's marker.
#[test]
fn the_owners_open_tells_a_run_another_process_trains_from_a_crash() {
    let t = tmp("run-markers-open");
    let root = t.0.join("training");
    let store = root.join(service::RUNS_FILE);
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = Arc::new(TrainFake::new());
    // One finished record to copy from.
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    let id = svc.enqueue(j).unwrap();
    svc.wait(&id, Duration::from_secs(20)).unwrap();
    let base = serde_json::to_value(svc.records().remove(0)).unwrap();
    svc.shutdown();
    std::fs::remove_dir_all(base["run_dir"].as_str().unwrap()).unwrap();
    let records: Vec<serde_json::Value> = ["live", "crashed", "ended"]
        .iter()
        .map(|id| {
            let dir = root.join(id);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(LOG_FILE), "log\n").unwrap();
            let mut v = base.clone();
            v["id"] = (*id).into();
            v["name"] = format!("night-{id}").into();
            v["state"] = "running".into();
            v["output"] = serde_json::Value::Null;
            v["registered"] = serde_json::Value::Null;
            v["run_dir"] = dir.to_string_lossy().into_owned().into();
            v
        })
        .collect();
    std::fs::write(&store, serde_json::to_vec(&records).unwrap()).unwrap();
    let saved = std::fs::read(&store).unwrap();
    let held = crate::storage::Busy::hold(&root.join("live"));
    let crashed_marker = crate::storage::busy::marker_of(&root.join("crashed"));
    std::fs::write(&crashed_marker, "12345\n").unwrap();
    let states = |runs: &[service::RunRecord]| -> Vec<(String, RunState)> {
        runs.iter().map(|r| (r.id.clone(), r.state)).collect()
    };
    let read = service::load_bare_records(&store);
    assert_eq!(
        states(&read),
        [
            ("live".into(), RunState::Running),
            ("crashed".into(), RunState::Failed),
            ("ended".into(), RunState::Failed),
        ]
    );
    assert!(read[2].error.as_deref().unwrap().starts_with("interrupted"));
    assert!(crashed_marker.exists(), "a reader deletes no marker");
    // While a queue owns the folder (another handle of its lock), nothing is interrupted.
    let owner = crate::training::task::QueueLock::try_take(
        &crate::training::task::queue_lock_file(&store),
        Duration::ZERO,
    )
    .unwrap()
    .unwrap();
    assert!(
        service::load_bare_records(&store)
            .iter()
            .all(|r| r.state == RunState::Running)
    );
    drop(owner);
    assert_eq!(
        std::fs::read(&store).unwrap(),
        saved,
        "readers write nothing"
    );
    // The sweep's work folders are elsewhere: a run's marker is none of them.
    assert!(crate::storage::sweep::crashed_work(&root).is_empty());
    assert!(crate::storage::sweep::kept_work(&root).is_empty());
    // And no run folder is unlisted.
    assert!(service::unlisted_run_dirs(&root, &read).is_empty());

    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(store.clone()),
    );
    assert!(!svc.foreign_owner());
    let opened = svc.records();
    assert_eq!(
        states(&opened),
        [
            ("live".into(), RunState::Failed),
            ("crashed".into(), RunState::Failed),
            ("ended".into(), RunState::Failed),
        ]
    );
    assert_eq!(opened[0].error.as_deref(), Some(service::STILL_RUNNING));
    for r in &opened[1..] {
        assert!(
            r.error.as_deref().unwrap().starts_with("interrupted"),
            "{r:?}"
        );
    }
    assert!(!crashed_marker.exists(), "the crash's marker is dealt with");
    assert!(crate::storage::busy::marker_of(&root.join("live")).exists());
    assert_eq!(states(&service::load_bare_records(&store)), states(&opened));
    // Its files are kept, guarded by the marker.
    assert!(svc.remove_with_files("live", |_| Ok(())).is_err());
    drop(held);
    svc.shutdown();
    // A folder whose record is gone is reported, never removed.
    let lost = root.join("20260101-000000-lost");
    std::fs::create_dir_all(&lost).unwrap();
    std::fs::write(lost.join(service::history::HISTORY_FILE), "").unwrap();
    std::fs::create_dir_all(root.join("exports")).unwrap();
    assert_eq!(
        service::unlisted_run_dirs(&root, &service::load_bare_records(&store)),
        std::slice::from_ref(&lost)
    );
    assert!(lost.is_dir());
}

/// A task that ends at once (the queue's tests of runs and tasks together).
struct NoopTask(String);

impl super::super::task::Task for NoopTask {
    fn id(&self) -> &str {
        &self.0
    }
    fn kind(&self) -> super::super::task::TaskKind {
        super::super::task::TaskKind::Import
    }
    fn title(&self) -> String {
        "noop".into()
    }
    fn steps(&self) -> usize {
        1
    }
    fn run(
        &self,
        _ctx: super::super::task::TaskContext<'_>,
        _report: &mut dyn FnMut(super::super::task::TaskReport<'_>),
        _cancel: &AtomicBool,
    ) -> Result<super::super::task::TaskOutcome> {
        Ok(super::super::task::TaskOutcome {
            summary: "done".into(),
            result: serde_json::Value::Null,
        })
    }
}

/// QA-023: waiting for a task and then for a run on one queue and one thread (each times out
/// while both are busy). One condvar waited on with both lists' mutexes panics on macOS ("a
/// condition variable with two mutexes").
#[test]
fn waiting_for_a_task_then_a_run_on_one_thread_is_fine() {
    let t = tmp("two-waits");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(fake.clone(), fake.clone(), Arc::new(NoHooks), None);
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.run_dir = t.0.join("training/a");
    let run = svc.enqueue(j).unwrap();
    let task = svc.enqueue_task(Box::new(NoopTask("t".into()))).unwrap();
    for _ in 0..2 {
        let r = svc.wait_task(&task, Duration::from_millis(30)).unwrap();
        assert!(r.state.is_busy());
        let r = svc.wait(&run, Duration::from_millis(30)).unwrap();
        assert!(r.state.is_busy());
    }
    assert!(svc.cancel(&run));
    assert!(
        !svc.wait(&run, Duration::from_secs(20))
            .unwrap()
            .state
            .is_busy()
    );
    assert_eq!(
        svc.wait_task(&task, Duration::from_secs(20)).unwrap().state,
        RunState::Done
    );
    svc.shutdown();
}

/// Audit 2026-11 (RA-127): a cancel while the dataset is assembled stops the write (it no longer
/// runs every frame to the end first), the run is cancelled in its Dataset stage, the
/// half-written `<run>/data` is gone and the export it read from is untouched.
#[test]
fn a_cancel_during_the_dataset_stage_stops_it_and_removes_the_data() {
    let t = tmp("cancel-dataset");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake::new();
    let cancel = AtomicBool::new(false);
    let mut saw_data = false;
    let data = j.run_dir.join("data");
    let r = run_training(
        &j,
        &fake,
        &fake,
        &NoHooks,
        &mut |p| match p {
            // The stage's first report comes before anything is written.
            TrainReport::Stage {
                stage: TrainStage::Dataset,
                percent: 0,
                ..
            } => cancel.store(true, Ordering::Relaxed),
            TrainReport::Prepared(_) => saw_data = true,
            _ => {}
        },
        &cancel,
    );
    let e = r.unwrap_err();
    assert!(e.cancelled, "{e:?}");
    assert_eq!(e.stage, Some(TrainStage::Dataset));
    assert!(!saw_data, "the dataset was written to the end");
    assert!(!data.exists(), "{} is left", data.display());
    assert!(j.request.datasets[0].join("classes.txt").is_file());
    assert!(
        fake.train_cmds
            .lock()
            .unwrap()
            .iter()
            .all(|c| c.display().contains("--self-check")),
        "no training started"
    );
}

/// QA-101: the queue's same-name check uses the name rule registration uses, so a run training
/// `RACCOON` or `raccoon.onnx` beside a queued `raccoon` is refused at enqueue, not after hours of
/// training when registering it fails.
#[test]
fn a_name_differing_only_in_case_or_extension_is_already_queued() {
    let t = tmp("queue-same-name");
    let fake = Arc::new(TrainFake {
        hang: true,
        ..TrainFake::new()
    });
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(NoHooks),
        Some(t.0.join("training").join("runs.json")),
    );
    let mut a = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    a.run_dir = t.0.join("training/a");
    let name = a.name.clone();
    let ida = svc.enqueue(a.clone()).unwrap();
    for (i, other) in [name.to_uppercase(), format!(" {name}.onnx")]
        .into_iter()
        .enumerate()
    {
        let mut dup = a.clone();
        dup.id = format!("other-{i}");
        dup.name = other.clone();
        let e = svc.enqueue(dup).unwrap_err();
        assert!(e.contains("already queued or running"), "{other}: {e}");
    }
    assert!(svc.cancel(&ida));
    let _ = svc.wait(&ida, Duration::from_secs(10));
    svc.shutdown();
}

/// Says every name is in the config already.
struct NameTaken;

impl Hooks for NameTaken {
    fn register(&self, _: &TrainOutput) -> Result<String> {
        panic!("a run whose name the config has is not registered")
    }
    fn benchmark(
        &self,
        _: &TrainOutput,
        _: &[String],
        _: &[String],
        _: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        panic!("not benchmarked")
    }
    fn config_has_model(&self, _: &str) -> bool {
        true
    }
}

/// QA-101: a model of the run's name added to the config after the enqueue check fails the run
/// when it starts, before any training command.
#[test]
fn a_name_the_config_gained_after_queueing_fails_the_run_before_training() {
    let t = tmp("name-taken");
    let j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    let fake = TrainFake::new();
    let (r, _) = run(&j, &fake, &NameTaken, &AtomicBool::new(false));
    let e = r.unwrap_err();
    assert!(
        e.message.contains("the config already has a model named"),
        "{}",
        e.message
    );
    assert!(fake.train_cmds.lock().unwrap().is_empty(), "nothing ran");
}

/// QA-103: Finish now during an attempt that then runs out of GPU memory early holds for the
/// retry: the stop request is there when the retry starts, and the log says so. A stop request
/// left from before the run is still removed before the first attempt.
#[test]
fn a_finish_request_carries_over_to_the_out_of_memory_retry() {
    let t = tmp("finish-oom");
    let mut j = job(&t.0, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64);
    j.request.recipe.batch = 8;
    let stale = stop_file(&j.run_dir);
    std::fs::create_dir_all(stale.parent().unwrap()).unwrap();
    std::fs::write(&stale, "an earlier run").unwrap();
    let fake = TrainFake {
        oom_above: Some(4),
        oom_epochs: 1,
        finish_before_oom: true,
        ..TrainFake::new()
    };
    let mut lines = Vec::new();
    let r = run_training(
        &j,
        &fake,
        &fake,
        &NoHooks,
        &mut |p| {
            if let TrainReport::Line(l) = p {
                lines.push(l.to_string());
            }
        },
        &AtomicBool::new(false),
    );
    r.unwrap();
    assert_eq!(train_batches(&fake), [8, 4]);
    assert_eq!(
        *fake.stop_at_start.lock().unwrap(),
        [false, true],
        "the stale request removed, the user's kept for the retry"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("finish requested: the retry stops after its first epoch")),
        "{lines:?}"
    );
}

mod batch;
mod folder;
mod put_in_place;
mod retries;
mod transcript;

/// The log cap: lines up to the cap are written, the line that crosses it becomes the one cut
/// note, nothing follows it, and a reopened log (a retry export of the run) appends nothing more.
#[test]
fn the_log_is_cut_once_at_its_cap_and_stays_cut_when_reopened() {
    let d = tmp("log-cap");
    let path = d.0.join(LOG_FILE);
    let cap = 100;
    let note = cut_note(cap);
    let mut log = Log::open_capped(&path, cap);
    for i in 0..20 {
        log.line(&format!("line {i:02} of the run"));
    }
    drop(log);
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    // 17 bytes + newline each: five lines fit in 100, the sixth crosses it.
    assert_eq!(lines.len(), 6, "{text}");
    assert_eq!(lines[4], "line 04 of the run");
    assert_eq!(lines[5], note);
    assert_eq!(text.matches("[log cut at").count(), 1);

    // Reopened: nothing appended, not even a second note.
    let mut again = Log::open_capped(&path, cap);
    again.line("after the retry");
    drop(again);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}

/// A reopened log counts what it already holds: the retry's lines go on only up to the one cap.
#[test]
fn a_reopened_log_counts_its_size_toward_the_cap() {
    let d = tmp("log-reopen");
    let path = d.0.join(LOG_FILE);
    let cap = 100;
    let mut log = Log::open_capped(&path, cap);
    for i in 0..3 {
        log.line(&format!("line {i:02} of the run"));
    }
    drop(log);
    let mut again = Log::open_capped(&path, cap);
    for i in 3..20 {
        again.line(&format!("line {i:02} of the run"));
    }
    drop(again);
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 6, "{text}");
    assert_eq!(lines[5], cut_note(cap));
    // The production cap: whole megabytes in the note.
    assert_eq!(cut_note(MAX_LOG_BYTES), "[log cut at 20 MB]");
}

/// A log cut by one long line can end under its cap (the dropped line is not in the file): the
/// note at its end, not the size, keeps a reopened log closed.
#[test]
fn a_log_cut_under_its_cap_stays_cut_when_reopened() {
    let d = tmp("log-short-cut");
    let path = d.0.join(LOG_FILE);
    let cap = 100;
    let mut log = Log::open_capped(&path, cap);
    for i in 0..3 {
        log.line(&format!("line {i:02} of the run"));
    }
    log.line(&"x".repeat(60));
    drop(log);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.len() < 100, "{text}");
    assert!(text.ends_with(&format!("{}\n", cut_note(cap))), "{text}");
    let mut again = Log::open_capped(&path, cap);
    again.line("short");
    drop(again);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}
