//! The training environment: the export's trust model ([`super`]: pinned uv, Python 3.13 and
//! hashed wheels, minimal child environment, process-tree kill, bounded output) applied to a
//! second virtual environment, `tools/train-env`, with GPU builds of PyTorch and the trainers
//! (`scripts/requirements-model-train.txt`, locks `scripts/model-export/locks/train-*.txt`).
//! [`crate::training`] runs the stages; this module only knows the files, the locks and the
//! commands.
//!
//! - **Locks**: macOS arm64 (PyPI, Apple MPS); Windows / Linux x86_64 with the PyTorch CUDA 12.6
//!   builds (compute capability 6.1 to 9.0) or CUDA 13.0 builds (Blackwell, 10.0 / 12.0, needs a
//!   CUDA 13 driver). [`TrainLane`] picks one; [`crate::training::capability`] picks the lane.
//! - **Shared with the export**: `tool:uv`, `tools/python` (uv's Python installs), the uv cache
//!   and the Ultralytics base weights (`tools/export-weights/<name>`). The environment is built
//!   by [`super::prepare_env`] under the export lock, so an export and a training setup never
//!   run uv at the same time; the training itself holds its own lock (`tools/.train.lock`) so
//!   one training runs at a time across processes while exports go on. "Remove training
//!   environment" ([`remove_train_env`], the uv cache included) holds both locks while it
//!   deletes and never deletes either lock file. An environment whose base Python
//!   (`pyvenv.cfg`'s `home`) is gone is not ready and is rebuilt.
//! - **Extending**: the import / auto-label stages add their packages to
//!   `scripts/requirements-model-train.txt` and regenerate the locks; the environment marker
//!   (lock name + SHA-256) makes every existing environment rebuild once.

use super::*;

/// The training script (`scripts/train_model.py`), written into the work directory before it runs.
pub(crate) static TRAIN_SCRIPT: &str = include_str!("../../../scripts/train_model.py");
/// File name of the training script in the work directory.
pub(crate) const TRAIN_SCRIPT_NAME: &str = "train_model.py";
/// The footage import helpers (`scripts/import_footage.py`).
pub(crate) static IMPORT_SCRIPT: &str = include_str!("../../../scripts/import_footage.py");
/// File name of the import helpers in the work directory.
pub(crate) const IMPORT_SCRIPT_NAME: &str = "import_footage.py";
/// The auto-labeler (`scripts/autolabel.py`).
pub(crate) static AUTOLABEL_SCRIPT: &str = include_str!("../../../scripts/autolabel.py");
/// File name of the auto-labeler in the work directory.
pub(crate) const AUTOLABEL_SCRIPT_NAME: &str = "autolabel.py";

static LOCK_TRAIN_MACOS_ARM64: &str =
    include_str!("../../../scripts/model-export/locks/train-macos-arm64.txt");
static LOCK_TRAIN_CU126_WINDOWS: &str =
    include_str!("../../../scripts/model-export/locks/train-cu126-windows-x86_64.txt");
static LOCK_TRAIN_CU126_LINUX: &str =
    include_str!("../../../scripts/model-export/locks/train-cu126-linux-x86_64.txt");
static LOCK_TRAIN_CU130_WINDOWS: &str =
    include_str!("../../../scripts/model-export/locks/train-cu130-windows-x86_64.txt");
static LOCK_TRAIN_CU130_LINUX: &str =
    include_str!("../../../scripts/model-export/locks/train-cu130-linux-x86_64.txt");

/// Which PyTorch build the training environment gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrainLane {
    /// macOS arm64, PyTorch from PyPI (Metal Performance Shaders).
    Mps,
    /// PyTorch CUDA 12.6 builds: kernels for compute capability 5.0-9.0 (Windows also 6.1);
    /// any driver with CUDA 12.
    Cu126,
    /// PyTorch CUDA 13.0 builds: 7.5-12.0 (Blackwell); a CUDA 13 driver.
    Cu130,
}

impl TrainLane {
    pub const fn as_str(self) -> &'static str {
        match self {
            TrainLane::Mps => "mps",
            TrainLane::Cu126 => "cu126",
            TrainLane::Cu130 => "cu130",
        }
    }

    /// Download of the environment (uv, Python and the wheels; rough, from the lock's wheel
    /// sizes) and disk use afterwards.
    pub const fn estimate(self) -> (u64, u64) {
        match self {
            TrainLane::Mps => (450_000_000, 1_500_000_000),
            TrainLane::Cu126 | TrainLane::Cu130 => (3_200_000_000, 6_500_000_000),
        }
    }
}

/// The lock of `lane` on `(os, arch)`; None = no training environment there.
pub(crate) fn train_lock(os: &str, arch: &str, lane: TrainLane) -> Option<PackageLock> {
    let (name, text, backend) = match (os, arch, lane) {
        ("macos", "aarch64", TrainLane::Mps) => {
            ("train-macos-arm64.txt", LOCK_TRAIN_MACOS_ARM64, None)
        }
        ("windows", "x86_64", TrainLane::Cu126) => (
            "train-cu126-windows-x86_64.txt",
            LOCK_TRAIN_CU126_WINDOWS,
            Some("cu126"),
        ),
        ("linux", "x86_64", TrainLane::Cu126) => (
            "train-cu126-linux-x86_64.txt",
            LOCK_TRAIN_CU126_LINUX,
            Some("cu126"),
        ),
        ("windows", "x86_64", TrainLane::Cu130) => (
            "train-cu130-windows-x86_64.txt",
            LOCK_TRAIN_CU130_WINDOWS,
            Some("cu130"),
        ),
        ("linux", "x86_64", TrainLane::Cu130) => (
            "train-cu130-linux-x86_64.txt",
            LOCK_TRAIN_CU130_LINUX,
            Some("cu130"),
        ),
        _ => return None,
    };
    Some(PackageLock {
        name,
        text,
        torch_backend: backend,
    })
}

/// Where the training environment and its files live (all under `<data root>/tools`, except the
/// runs, which go to the training folder).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainPaths {
    /// The export's paths with `env` = `tools/train-env` (what [`super::prepare_env`] builds).
    pub export: Paths,
    /// `tools/train-weights`: base weights other than the Ultralytics `.pt` files.
    pub weights: PathBuf,
    /// `tools/train-config`: `YOLO_CONFIG_DIR`, `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`.
    pub config: PathBuf,
    /// `tools/train-work`: the scripts written before a run.
    pub scripts: PathBuf,
}

impl TrainPaths {
    pub fn new(root: &Path, models: PathBuf) -> Self {
        let mut export = Paths::new(root, models);
        export.env = export.tools.join(TRAIN_ENV_DIR);
        Self {
            weights: root.join(catalog::TRAIN_WEIGHTS_DEST),
            config: export.tools.join("train-config"),
            scripts: export.tools.join("train-work"),
            export,
        }
    }

    pub fn for_config(config: &crate::config::Config) -> Self {
        Self::new(&config.data_root(), config.data_path(&config.models_dir))
    }

    /// Directory the weights `res` are installed in: `tools/train-weights/<key>` for a labeler
    /// checkpoint (`autolabel:` ids; RF-DETR's training base pin keeps its training directory),
    /// the export's weights directory for the Ultralytics pins (shared with exports),
    /// `tools/train-weights/<id without prefix>` otherwise.
    pub fn weights_dir(&self, res: &Resource) -> PathBuf {
        if res.id.starts_with(catalog::AUTOLABEL_PREFIX) {
            return self.weights.join(catalog::install_key(res));
        }
        match res.model_name() {
            Some(name) => self.export.weights_of(name),
            None => self.weights.join(
                res.id
                    .strip_prefix(catalog::TRAIN_BASE_PREFIX)
                    .unwrap_or(res.id),
            ),
        }
    }

    /// Cross-process training lock (one training at a time).
    pub fn train_lock_file(&self) -> PathBuf {
        self.export.tools.join(TRAIN_LOCK_NAME)
    }

    /// What "Remove training environment" deletes: the environment, its base weights, settings and
    /// scripts, and the uv cache it shares with the export (rebuildable: a finished setup deletes
    /// it, so what is left is a failed or cancelled setup's download, GBs on the CUDA lanes). The
    /// shared uv and Python stay for the export.
    pub fn removable(&self) -> Vec<PathBuf> {
        vec![
            self.export.env.clone(),
            self.weights.clone(),
            self.config.clone(),
            self.scripts.clone(),
            self.export.uv_cache.clone(),
        ]
    }
}

/// The training environment is complete for `lock`.
pub fn train_env_ready(paths: &TrainPaths, platform: Platform, lane: TrainLane) -> bool {
    train_lock(platform.os, platform.arch, lane)
        .is_some_and(|l| env_ready(&paths.export, platform, &l))
}

/// Delete the training environment, its base weights and settings and the uv cache
/// ([`TrainPaths::removable`]; not uv or Python, which the export shares, nor the training runs),
/// holding both tool locks (`hold_tools`), so no uv of an export or a setup is writing the cache:
/// refused with [`super::ToolsBusy`] while a training, import, auto-label, dataset check, an
/// environment setup or an export (of this process or another) holds one. The lock files stay.
pub fn remove_train_env(paths: &TrainPaths) -> Result<()> {
    let Some(_held) = hold_tools(&paths.export)? else {
        return Ok(());
    };
    for d in paths.removable() {
        manager::remove_any(&d)?;
    }
    Ok(())
}

/// An [`ExportJob`] for the environment stages of a training (`resource`: the run's base
/// weights; [`super::prepare_env`] does not use it).
pub fn env_job(paths: &TrainPaths, resource: &'static Resource, platform: Platform) -> ExportJob {
    ExportJob {
        resource,
        paths: paths.export.clone(),
        platform,
        timeouts: Timeouts::default(),
        system_dir: vc_runtime::system_dir(),
        task: SETUP_TASK,
    }
}

/// [`ExportJob::task`] of [`env_job`]: its failures say "then try again" and name the training
/// environment.
pub(crate) const SETUP_TASK: &str = "training environment setup";

/// Set up `tools/train-env` for `lane` (uv, Python, packages, Visual C++ runtime) under the export
/// lock. Reports the export's [`Stage`]s. Returns System32's `msvcp140.dll` version once probed.
pub(crate) fn prepare_train_env(
    job: &ExportJob,
    lane: TrainLane,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(Progress<'_>),
    cancel: &AtomicBool,
) -> Result<Option<vc_runtime::FileVersion>, ExportError> {
    let mut current = None;
    let (os, arch) = (job.platform.os, job.platform.arch);
    let result = (|| -> Result<Option<vc_runtime::FileVersion>> {
        let lock = train_lock(os, arch, lane).ok_or_else(|| {
            anyhow!(
                "no training environment for {os}/{arch} with {}: training needs an NVIDIA GPU on \
                 Windows or Linux x86_64, or Apple silicon",
                lane.as_str()
            )
        })?;
        std::fs::create_dir_all(&job.paths.tools)
            .with_context(|| format!("creating {}", job.paths.tools.display()))?;
        current = Some(Stage::Uv);
        report(Progress::Stage {
            stage: Stage::Uv,
            percent: None,
            detail: "checking the toolchain",
        });
        let _lock = ExportLock::acquire(
            &job.paths.lock_file(),
            cancel,
            job.timeouts.lock_wait,
            || {
                tracing::info!("a model export is running; the training setup waits for it");
            },
        )?;
        prepare_env(
            job,
            &lock,
            false,
            runner,
            fetcher,
            report,
            cancel,
            &mut current,
        )
    })();
    // The child failures are explained inside `prepare_env`, with `job.task` (QA-084).
    result.map_err(|e| ExportError::from_run(&e, current, cancel))
}

/// How long [`TrainLock::try_acquire`] retries a lock that looks held.
pub const LOCK_GRACE: Duration = Duration::from_secs(1);

/// File name of the training lock in `tools/` ([`TrainPaths::train_lock_file`]).
pub(crate) const TRAIN_LOCK_NAME: &str = ".train.lock";
/// Folder of the training environment in `tools/`.
pub(crate) const TRAIN_ENV_DIR: &str = "train-env";

/// Exclusive cross-process training lock; released on drop.
#[derive(Debug)]
pub struct TrainLock {
    _file: std::fs::File,
    path: PathBuf,
}

impl TrainLock {
    /// The lock file this holds.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Take the lock, or fail within [`LOCK_GRACE`] naming the holder's likely identity.
    ///
    /// A child process this process spawns at the moment a lock file is open shares that open
    /// file (until the child execs), so a lock just released can look held for a moment; a real
    /// holder (a training run) keeps it for minutes. Measured: 64-108 of 20,000 back-to-back
    /// acquires failed while other threads spawned `sh -c true`, none with the grace.
    pub fn try_acquire(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        match Self::try_hold(path).with_context(|| format!("locking {}", path.display()))? {
            Some(lock) => Ok(lock),
            None => bail!(
                "another process (the service or a `blue-onyx-prism train` command) is training \
                 a model and holds {}; wait for it to finish or cancel it, then try again",
                path.display()
            ),
        }
    }

    /// [`Self::try_acquire`] in an existing folder, None when the lock stays held for
    /// [`LOCK_GRACE`] (for callers that refuse with their own message).
    pub(crate) fn try_hold(path: &Path) -> std::io::Result<Option<Self>> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        let waited = crate::fsx::lock_wait_with(
            &file,
            crate::fsx::LockKind::Exclusive,
            crate::fsx::deadline_after(LOCK_GRACE),
            crate::fsx::Pauses::fixed(Duration::from_millis(20)),
            || true,
        )?;
        Ok(matches!(waited, crate::fsx::Waited::Held).then(|| Self {
            _file: file,
            path: path.to_path_buf(),
        }))
    }
}

/// The training environment's Python running `args` as
/// `python -X faulthandler -X utf8 -u -I <args>` (UTF-8 output: rich's box-drawing tables, e.g.
/// RF-DETR's validation summary, crash the cp1252 pipe of a Windows child otherwise), offline
/// (`YOLO_OFFLINE`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), with its settings and caches in
/// `tools/train-config` and the MPS CPU fallback on (ops MPS lacks run on the CPU). It runs below
/// normal priority ([`Cmd::low_priority`]: training, import and auto-label keep every core busy
/// for hours) and `BOP_EXPORT_THREADS` ([`export_threads`]) caps the CPU threads of the export
/// and ONNX Runtime check after training.
pub fn train_python_cmd(
    paths: &TrainPaths,
    platform: Platform,
    stage: Stage,
    cwd: &Path,
    timeout: Duration,
    args: Vec<OsString>,
) -> Cmd {
    let cfg = |sub: &str| paths.config.join(sub).into_os_string();
    let mut all: Vec<OsString> = super::stages::PYTHON_FLAGS
        .iter()
        .map(OsString::from)
        .collect();
    all.extend(args);
    Cmd {
        stage,
        program: paths.export.env_python(platform.os == "windows"),
        args: all,
        env: vec![
            ("YOLO_OFFLINE".into(), "1".into()),
            ("YOLO_AUTOINSTALL".into(), "false".into()),
            ("YOLO_CONFIG_DIR".into(), cfg("ultralytics")),
            ("HF_HUB_OFFLINE".into(), "1".into()),
            ("TRANSFORMERS_OFFLINE".into(), "1".into()),
            // transformers 5.25+ loads compute kernels (code) from the Hub by default.
            ("USE_HUB_KERNELS".into(), "NO".into()),
            ("HF_HUB_DISABLE_TELEMETRY".into(), "1".into()),
            ("HF_HOME".into(), cfg("huggingface")),
            ("TORCH_HOME".into(), cfg("torch")),
            ("MPLCONFIGDIR".into(), cfg("matplotlib")),
            ("MPLBACKEND".into(), "Agg".into()),
            ("PYTORCH_ENABLE_MPS_FALLBACK".into(), "1".into()),
            // rfdetr / Lightning telemetry and update checks.
            ("RF_HOME".into(), cfg("rfdetr")),
            ("WANDB_MODE".into(), "disabled".into()),
            ("PL_DISABLE_FORK".into(), "1".into()),
            (
                "BOP_EXPORT_THREADS".into(),
                export_threads(crate::backend::cpu_threads::physical_cores())
                    .to_string()
                    .into(),
            ),
        ],
        cwd: cwd.to_path_buf(),
        timeout,
        low_priority: true,
    }
}

/// CPU threads of the export after training (PyTorch's trace and the ONNX Runtime check) on a
/// machine with `physical` cores: all but one, at least one (pure).
pub fn export_threads(physical: usize) -> usize {
    physical.saturating_sub(1).max(1)
}

/// Write the training and export scripts into `tools/train-work`; returns their paths.
pub fn write_scripts(paths: &TrainPaths) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(&paths.scripts)
        .with_context(|| format!("creating {}", paths.scripts.display()))?;
    std::fs::create_dir_all(&paths.config)
        .with_context(|| format!("creating {}", paths.config.display()))?;
    let train = paths.scripts.join(TRAIN_SCRIPT_NAME);
    let export = paths.scripts.join(SCRIPT_NAME);
    std::fs::write(&train, TRAIN_SCRIPT).with_context(|| format!("writing {}", train.display()))?;
    std::fs::write(&export, EXPORT_SCRIPT)
        .with_context(|| format!("writing {}", export.display()))?;
    Ok((train, export))
}

/// Write the import and auto-label scripts into `tools/train-work`; returns their paths.
pub fn write_task_scripts(paths: &TrainPaths) -> Result<(PathBuf, PathBuf)> {
    std::fs::create_dir_all(&paths.scripts)
        .with_context(|| format!("creating {}", paths.scripts.display()))?;
    std::fs::create_dir_all(&paths.config)
        .with_context(|| format!("creating {}", paths.config.display()))?;
    let import = paths.scripts.join(IMPORT_SCRIPT_NAME);
    let label = paths.scripts.join(AUTOLABEL_SCRIPT_NAME);
    std::fs::write(&import, IMPORT_SCRIPT)
        .with_context(|| format!("writing {}", import.display()))?;
    std::fs::write(&label, AUTOLABEL_SCRIPT)
        .with_context(|| format!("writing {}", label.display()))?;
    Ok((import, label))
}

/// `e` with the likely cause and next action of a recognized child failure (out of memory, a
/// missing DLL, disk full, ...), for a Python script of the training environment. `task` names
/// what ran in the message: "training", "auto-label" or "import".
pub fn explain_train_failure(
    e: anyhow::Error,
    paths: &TrainPaths,
    platform: Platform,
    task: &'static str,
) -> anyhow::Error {
    failure::explain(
        e,
        &failure::FailureContext {
            windows: platform.os == "windows",
            system_msvcp140: None,
            tools: &paths.export.tools,
            python_script: true,
            task,
        },
    )
}

#[cfg(test)]
mod train_env_tests {
    use super::super::fake::Fake;
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("bop-train-env-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn resource(id: &'static str, provides: catalog::Provides) -> Resource {
        Resource {
            id,
            kind: ResourceKind::Model,
            version: "1",
            platform: None,
            parts: &[],
            dest: "x",
            provides,
            title: "t",
            description: "d",
            license: "l",
        }
    }

    #[test]
    fn weights_dir_by_id_prefix() {
        let paths = TrainPaths::new(Path::new("/root"), PathBuf::from("/root/models"));
        // A labeler checkpoint: `tools/train-weights/<key>`.
        let labeler = resource("autolabel:mm-gdino-tiny", catalog::Provides::CudaLibs);
        assert_eq!(
            paths.weights_dir(&labeler),
            paths.weights.join("mm-gdino-tiny")
        );
        // Not a labeler and not a model: the id without the training-base prefix.
        let base = resource("train-base:rfdetr-l", catalog::Provides::CudaLibs);
        assert_eq!(paths.weights_dir(&base), paths.weights.join("rfdetr-l"));
        // A model pin: the export's weights directory.
        let model = resource(
            "model:yolo26s",
            catalog::Provides::Model {
                name: "yolo26s",
                family: crate::model::ModelFamilyKind::Yolo26,
            },
        );
        assert_eq!(
            paths.weights_dir(&model),
            paths.export.weights_of("yolo26s")
        );
    }

    #[test]
    fn locks_exist_per_lane_and_are_hashed() {
        for (os, arch, lane, backend) in [
            ("macos", "aarch64", TrainLane::Mps, None),
            ("windows", "x86_64", TrainLane::Cu126, Some("cu126")),
            ("linux", "x86_64", TrainLane::Cu126, Some("cu126")),
            ("windows", "x86_64", TrainLane::Cu130, Some("cu130")),
            ("linux", "x86_64", TrainLane::Cu130, Some("cu130")),
        ] {
            let l = train_lock(os, arch, lane).unwrap();
            assert_eq!(l.torch_backend, backend);
            assert!(l.text.contains("--hash=sha256:"), "{}", l.name);
            for pkg in [
                "ultralytics==",
                "rfdetr==",
                "transformers==",
                "accelerate==",
                "onnxruntime==",
                // Footage import and auto-labelling.
                "av==",
                "yt-dlp==",
            ] {
                assert!(l.text.contains(pkg), "{} lacks {pkg}", l.name);
            }
            // One OpenCV build only (a second would overwrite cv2).
            assert!(!l.text.contains("opencv-python-headless=="), "{}", l.name);
            if let Some(b) = backend {
                assert!(l.text.contains(&format!("torch==2.14.1+{b}")), "{}", l.name);
            }
        }
        assert!(train_lock("macos", "aarch64", TrainLane::Cu126).is_none());
        assert!(train_lock("linux", "aarch64", TrainLane::Cu126).is_none());
        assert!(train_lock("windows", "x86_64", TrainLane::Mps).is_none());
    }

    #[test]
    fn paths_share_uv_and_python_with_the_export() {
        let root = Path::new("/data");
        let p = TrainPaths::new(root, root.join("models"));
        let e = Paths::new(root, root.join("models"));
        assert_eq!(p.export.env, root.join("tools/train-env"));
        assert_eq!(p.export.uv_dir, e.uv_dir);
        assert_eq!(p.export.python_installs, e.python_installs);
        assert_eq!(p.export.lock_file(), e.lock_file());
        let yolo = catalog::export_model("yolo26n").unwrap();
        assert_eq!(p.weights_dir(yolo), e.weights_of("yolo26n"));
        let rf = catalog::base_weights(catalog::TrainFamily::Rfdetr, "nano").unwrap();
        assert_eq!(
            p.weights_dir(rf),
            root.join("tools/train-weights/rfdetr-nano")
        );
        assert!(!p.removable().contains(&e.uv_dir));
        assert!(!p.removable().contains(&e.python_installs));
        assert!(p.removable().contains(&e.uv_cache));
    }

    /// Audit 2026-11 (RA-058): a failed or cancelled setup leaves `tools/uv-cache` (GBs of wheels
    /// on the CUDA lanes); "Remove training environment" deletes it, under the tool locks: while
    /// an export or a setup holds `.model-export.lock` (its uv may be filling the cache) nothing
    /// goes. uv and Python stay for the export, and so do the lock files.
    #[test]
    fn removing_the_env_deletes_a_left_uv_cache_under_the_tool_locks() {
        let root = tmp("remove-uv-cache");
        let p = TrainPaths::new(&root, root.join("models"));
        for d in [
            &p.export.env,
            &p.export.uv_cache,
            &p.export.uv_dir,
            &p.export.python_installs,
            &p.weights,
        ] {
            std::fs::create_dir_all(d.join("sub")).unwrap();
            std::fs::write(d.join("sub").join("f"), b"x").unwrap();
        }
        let held = ExportLock::try_acquire(&p.export.lock_file())
            .unwrap()
            .unwrap();
        let e = remove_train_env(&p).unwrap_err();
        assert!(e.is::<ToolsBusy>(), "{e:#}");
        assert!(p.export.uv_cache.join("sub/f").is_file(), "nothing removed");
        assert!(p.export.env.join("sub/f").is_file(), "nothing removed");
        drop(held);
        // The removal's own lock try has LOCK_GRACE for a lock just dropped.
        remove_train_env(&p).unwrap();
        assert!(!p.export.uv_cache.exists(), "the cache is gone");
        assert!(!p.export.env.exists() && !p.weights.exists());
        assert!(p.export.uv_dir.join("sub/f").is_file(), "uv stays");
        assert!(p.export.python_installs.join("sub/f").is_file());
        assert!(p.export.lock_file().is_file() && p.train_lock_file().is_file());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn env_setup_installs_the_cuda_lock_with_its_torch_index() {
        let root = tmp("setup");
        let p = TrainPaths::new(&root, root.join("models"));
        let fake = Fake::new();
        let res = catalog::export_model("yolo26n").unwrap();
        let job = env_job(&p, res, Platform::LINUX_X64);
        let cancel = AtomicBool::new(false);
        let mut stages = Vec::new();
        prepare_train_env(
            &job,
            TrainLane::Cu126,
            &fake,
            &fake,
            &mut |pr| {
                if let Progress::Stage { stage, .. } = pr {
                    stages.push(stage);
                }
            },
            &cancel,
        )
        .unwrap();
        let cmds = fake.cmds();
        let pip = cmds.iter().find(|c| c.contains(" pip install ")).unwrap();
        assert!(pip.contains("--torch-backend cu126"), "{pip}");
        assert!(pip.contains("--require-hashes"), "{pip}");
        assert!(
            pip.contains(&root.join("tools").join("train-env").display().to_string()),
            "{pip}"
        );
        assert!(train_env_ready(&p, Platform::LINUX_X64, TrainLane::Cu126));
        assert!(!train_env_ready(&p, Platform::LINUX_X64, TrainLane::Cu130));
        assert!(stages.contains(&Stage::Packages));
        // The export environment is untouched.
        assert!(!Paths::new(&root, root.join("models")).env.exists());
        // A second setup reuses it.
        let n = fake.runs.load(Ordering::SeqCst);
        prepare_train_env(&job, TrainLane::Cu126, &fake, &fake, &mut |_| {}, &cancel).unwrap();
        assert_eq!(fake.runs.load(Ordering::SeqCst), n);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// QA-084: a full disk while the training environment's packages install is worded for the
    /// setup ("then try again"), never for an export.
    #[test]
    fn a_failed_env_setup_is_not_worded_for_an_export() {
        let root = tmp("setup-disk");
        let p = TrainPaths::new(&root, root.join("models"));
        let fake = Fake {
            fail_on: Some(" pip install "),
            fail_lines: vec!["error: failed to write: No space left on device (os error 28)"],
            ..Fake::new()
        };
        let res = catalog::export_model("yolo26n").unwrap();
        let job = env_job(&p, res, Platform::LINUX_X64);
        let cancel = AtomicBool::new(false);
        let e = prepare_train_env(&job, TrainLane::Cu126, &fake, &fake, &mut |_| {}, &cancel)
            .unwrap_err();
        assert_eq!(e.stage, Some(Stage::Packages));
        assert!(!e.cancelled);
        let first = e.message.split(" [").next().unwrap_or_default();
        assert!(
            first.starts_with("the disk holding") && first.ends_with("then try again"),
            "{}",
            e.message
        );
        assert!(!e.message.contains("export again"), "{}", e.message);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn train_lock_is_exclusive() {
        let root = tmp("lock");
        let path = root.join(".train.lock");
        let held = TrainLock::try_acquire(&path).unwrap();
        let e = TrainLock::try_acquire(&path).unwrap_err();
        assert!(format!("{e:#}").contains("another process"), "{e:#}");
        drop(held);
        TrainLock::try_acquire(&path).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn export_threads_keep_a_core_free() {
        assert_eq!(export_threads(0), 1);
        assert_eq!(export_threads(1), 1);
        assert_eq!(export_threads(2), 1);
        assert_eq!(export_threads(6), 5);
    }

    #[test]
    fn python_cmd_is_offline_with_the_mps_fallback() {
        let p = TrainPaths::new(Path::new("/d"), PathBuf::from("/d/models"));
        let c = train_python_cmd(
            &p,
            Platform::MACOS_ARM64,
            Stage::Export,
            Path::new("/w"),
            Duration::from_secs(5),
            vec!["x.py".into()],
        );
        assert_eq!(
            c.program,
            Path::new("/d")
                .join("tools")
                .join("train-env")
                .join("bin")
                .join("python")
        );
        assert_eq!(
            c.args[..6],
            ["-X", "faulthandler", "-X", "utf8", "-u", "-I"].map(OsString::from)
        );
        let get = |k: &str| c.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("HF_HUB_OFFLINE"), Some("1".into()));
        assert_eq!(get("YOLO_OFFLINE"), Some("1".into()));
        assert_eq!(get("USE_HUB_KERNELS"), Some("NO".into()));
        assert_eq!(get("PYTORCH_ENABLE_MPS_FALLBACK"), Some("1".into()));
        assert!(c.low_priority, "training helpers run below normal priority");
        let threads = get("BOP_EXPORT_THREADS").unwrap();
        let n: usize = threads.to_str().unwrap().parse().unwrap();
        assert!(n >= 1);
        assert_eq!(
            get("HF_HOME"),
            Some(
                Path::new("/d")
                    .join("tools")
                    .join("train-config")
                    .join("huggingface")
                    .into_os_string()
            )
        );
    }
}
