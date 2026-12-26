//! The stage machine: [`run_export`] runs uv -> Python -> packages -> Visual C++ runtime ->
//! self-check -> weights -> export -> install over the two seams, reporting [`Progress`] and honoring cancellation. Installing the
//! outputs is all-or-nothing (previous files are restored on failure).

use super::*;

/// One export to run.
#[derive(Debug, Clone)]
pub struct ExportJob {
    pub resource: &'static Resource,
    pub paths: Paths,
    pub platform: Platform,
    pub timeouts: Timeouts,
    /// Where the system's Visual C++ runtime DLLs are probed on Windows (`%SystemRoot%\System32`;
    /// None: treated as absent). Tests point it at a directory of their own.
    pub system_dir: Option<PathBuf>,
    /// Free bytes on the volume of a folder, None when unknown (tests set it).
    pub free_space: fn(&Path) -> Option<u64>,
    /// What the job is for, in its failure messages (`failure::FailureContext::task`):
    /// "export" ([`Self::new`]) or "training environment setup" (`train::env_job`), so a
    /// failed setup is never told to "export again" (QA-084).
    pub task: &'static str,
}

impl ExportJob {
    pub fn new(resource: &'static Resource, paths: Paths) -> Self {
        Self {
            resource,
            paths,
            platform: Platform::current(),
            timeouts: Timeouts::default(),
            system_dir: vc_runtime::system_dir(),
            free_space,
            task: "export",
        }
    }
}

/// [`ExportJob::free_space`] outside tests. The crate's own tests must not depend on the disk they run on:
/// it is unknown there, unless a test asks for it.
fn free_space(dir: &Path) -> Option<u64> {
    #[cfg(test)]
    if !crate::training::preflight::REAL_DISK.with(std::cell::Cell::get) {
        return None;
    }
    crate::retention::free_bytes(dir)
}

/// Folder of the uv cache with the finished, unpacked wheels (uv's `CacheBucket::Archive`; look again when
/// [`catalog::UV_VERSION`] changes). uv clones or hard-links them into an environment on the same volume.
const UV_ARCHIVE_DIR: &str = "archive-v0";

/// Name of the lock file written into `tools/` for `uv pip install -r`.
pub(super) const LOCKFILE_NAME: &str = "model-export-requirements.lock.txt";

/// Global uv flags: no user/project config, no colors, our cache.
fn uv_cmd(job: &ExportJob, stage: Stage, timeout: Duration, args: &[&std::ffi::OsStr]) -> Cmd {
    let p = &job.paths;
    let windows = job.platform.os == "windows";
    let mut all: Vec<OsString> = vec!["--no-config".into(), "--color".into(), "never".into()];
    all.push("--cache-dir".into());
    all.push(p.uv_cache.clone().into_os_string());
    all.extend(args.iter().map(|a| a.to_os_string()));
    Cmd {
        stage,
        program: p.uv_exe(windows),
        args: all,
        env: vec![
            (
                "UV_PYTHON_INSTALL_DIR".into(),
                p.python_installs.clone().into_os_string(),
            ),
            ("UV_NO_CONFIG".into(), "1".into()),
            ("UV_NO_MODIFY_PATH".into(), "1".into()),
        ],
        cwd: p.tools.clone(),
        timeout,
        low_priority: false,
    }
}

/// The interpreter flags in front of every export and training script ([`python_cmd`],
/// `train::train_python_cmd`).
pub(crate) const PYTHON_FLAGS: [&str; 6] = ["-X", "faulthandler", "-X", "utf8", "-u", "-I"];

/// The environment's Python running `args` (the export script) as
/// `python -X faulthandler -X utf8 -u -I <args>`, offline, with its settings and caches under
/// `tools/`. `-X faulthandler` makes a native crash (an access violation while loading PyTorch's
/// DLLs) print the Python stack instead of exiting silently; `-X utf8` writes the piped output as
/// UTF-8 (on Windows it is the ANSI code page otherwise, and `-I` ignores `PYTHONIOENCODING`).
fn python_cmd(job: &ExportJob, stage: Stage, timeout: Duration, args: Vec<OsString>) -> Cmd {
    let p = &job.paths;
    let cfg = |sub: &str| p.yolo_config.join(sub).into_os_string();
    let mut all: Vec<OsString> = PYTHON_FLAGS.iter().map(OsString::from).collect();
    all.extend(args);
    Cmd {
        stage,
        program: p.env_python(job.platform.os == "windows"),
        args: all,
        env: vec![
            ("YOLO_OFFLINE".into(), "1".into()),
            ("YOLO_AUTOINSTALL".into(), "false".into()),
            (
                "YOLO_CONFIG_DIR".into(),
                p.yolo_config.clone().into_os_string(),
            ),
            ("HF_HUB_OFFLINE".into(), "1".into()),
            ("TRANSFORMERS_OFFLINE".into(), "1".into()),
            // transformers 5.25+ loads compute kernels (code) from the Hub by default.
            ("USE_HUB_KERNELS".into(), "NO".into()),
            ("HF_HUB_DISABLE_TELEMETRY".into(), "1".into()),
            ("HF_HOME".into(), cfg("huggingface")),
            ("TORCH_HOME".into(), cfg("torch")),
            ("MPLBACKEND".into(), "Agg".into()),
        ],
        cwd: p.work.clone(),
        timeout,
        low_priority: false,
    }
}

/// `e` with its likely cause and next action when it is a recognized child failure (see
/// `super::failure`). `msvcp140`: System32's version, once probed.
fn explained(
    e: anyhow::Error,
    job: &ExportJob,
    msvcp140: Option<vc_runtime::FileVersion>,
    python_script: bool,
) -> anyhow::Error {
    failure::explain(
        e,
        &failure::FailureContext {
            windows: job.platform.os == "windows",
            system_msvcp140: msvcp140,
            tools: &job.paths.tools,
            python_script,
            task: job.task,
        },
    )
}

/// Progress of `uv pip install` from its output: "Downloading torch (75.3MiB)", " Downloaded
/// torch", "Prepared 48 packages in 40s", "Installed 48 packages in 2s".
#[derive(Debug, Default)]
pub(super) struct PackagesProgress {
    downloading: usize,
    downloaded: usize,
}

impl PackagesProgress {
    pub(super) fn line(&mut self, line: &str) -> Option<(u8, String)> {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("Downloading ") {
            self.downloading += 1;
            return Some((self.percent(), format!("downloading {rest}")));
        }
        if let Some(rest) = l.strip_prefix("Downloaded ") {
            self.downloaded += 1;
            return Some((self.percent(), format!("downloaded {rest}")));
        }
        if l.starts_with("Prepared ") {
            return Some((90, l.to_string()));
        }
        if l.starts_with("Installed ") {
            return Some((100, l.to_string()));
        }
        None
    }

    fn percent(&self) -> u8 {
        let p = (self.downloaded.min(self.downloading).saturating_mul(85))
            .checked_div(self.downloading)
            .unwrap_or(0);
        u8::try_from(p).unwrap_or(85)
    }
}

fn python_line(report: &mut dyn FnMut(Progress<'_>), line: &str) {
    report(Progress::Line {
        stage: Stage::Python,
        line,
    });
}

pub(super) fn mb(b: u64) -> String {
    format!("{:.1}", b as f64 / 1e6)
}

/// One run of stages: its job, what runs commands and downloads for it, who hears of it, and where it is.
pub(crate) struct StageCtx<'a> {
    pub job: &'a ExportJob,
    pub runner: &'a dyn CommandRunner,
    pub fetcher: &'a dyn Fetcher,
    pub report: &'a mut dyn FnMut(Progress<'_>),
    pub cancel: &'a AtomicBool,
    /// The stage a failure is blamed on (None: no stage's fault).
    pub stage: Option<Stage>,
}

impl StageCtx<'_> {
    /// `stage` is where the run is now; tell who listens.
    pub fn enter(&mut self, stage: Stage, percent: Option<u8>, detail: &str) {
        self.stage = Some(stage);
        (self.report)(Progress::Stage {
            stage,
            percent,
            detail,
        });
    }

    /// [`Cancelled`] once the run is.
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            bail!(Cancelled);
        }
        Ok(())
    }
}

/// Run every stage of `job` (see the module docs). Progress and child output go to `report`.
pub(crate) fn run_export(
    job: &ExportJob,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(Progress<'_>),
    cancel: &AtomicBool,
) -> Result<ExportOutput, ExportError> {
    let mut cx = StageCtx {
        job,
        runner,
        fetcher,
        report,
        cancel,
        stage: None,
    };
    run_stages(&mut cx).map_err(|e| ExportError::from_run(&e, cx.stage, cancel))
}

impl ExportError {
    /// The error of a run that failed with `e` at `stage`: "cancelled" when `e` is a
    /// [`Cancelled`] or `cancel` is set, else `e`'s message with its causes.
    pub(crate) fn from_run(e: &anyhow::Error, stage: Option<Stage>, cancel: &AtomicBool) -> Self {
        let cancelled = e.downcast_ref::<Cancelled>().is_some() || cancel.load(Ordering::Relaxed);
        ExportError {
            stage,
            message: if cancelled {
                "cancelled".to_string()
            } else {
                format!("{e:#}")
            },
            cancelled,
        }
    }
}

fn run_stages(cx: &mut StageCtx<'_>) -> Result<ExportOutput> {
    let (job, runner, fetcher, cancel) = (cx.job, cx.runner, cx.fetcher, cx.cancel);
    let res = job.resource;
    let p = &job.paths;
    let (os, arch) = (job.platform.os, job.platform.arch);
    if res.kind != ResourceKind::ExportModel {
        bail!("{} is not an exportable model", res.id);
    }
    let name = res
        .model_name()
        .ok_or_else(|| anyhow!("{} has no model name", res.id))?;
    let (onnx_name, yaml_name) =
        catalog::export_files(res).ok_or_else(|| anyhow!("{} is not exportable", res.id))?;
    if let Some(why) = unsupported_reason(os, arch) {
        bail!(why);
    }
    let lock = package_lock(os, arch).ok_or_else(|| anyhow!("no package lock"))?;
    let recipe =
        catalog::export_recipe(res).ok_or_else(|| anyhow!("{} has no export recipe", res.id))?;
    let family = match res.provides {
        catalog::Provides::Model { family, .. } => family,
        _ => bail!("{} is not a model", res.id),
    };
    let estimate = catalog::toolchain_estimate(os, arch).map_or(0, |e| e.disk);

    std::fs::create_dir_all(&p.tools).with_context(|| format!("creating {}", p.tools.display()))?;
    cx.enter(Stage::Uv, None, "checking the toolchain");
    let _lock = ExportLock::acquire(&p.lock_file(), cancel, job.timeouts.lock_wait, || {
        tracing::info!(
            "another process is exporting a model; waiting up to {} min",
            job.timeouts.lock_wait.as_secs() / 60
        );
    })?;

    // Before anything is fetched. Under the lock: another export may be installing these files. No stage of
    // the toolchain is to blame for what this finds.
    cx.stage = None;
    let files = [onnx_name.as_str(), yaml_name.as_str()];
    if let Some(why) = manager::not_ours_in_the_way(res, &p.models, &files, cancel)? {
        bail!(why);
    }

    // 1-4. uv, Python, the packages, the Visual C++ runtime
    let msvcp140 = prepare_env(cx, &lock, estimate, true)?;
    cx.check()?;

    // 5. Self-check: import what the recipe needs (a broken library fails here in seconds).
    cx.enter(
        Stage::SelfCheck,
        Some(0),
        &format!("importing what {} needs", recipe.exporter()),
    );
    std::fs::create_dir_all(&p.work).with_context(|| format!("creating {}", p.work.display()))?;
    std::fs::create_dir_all(&p.yolo_config)
        .with_context(|| format!("creating {}", p.yolo_config.display()))?;
    let script = p.work.join(SCRIPT_NAME);
    std::fs::write(&script, EXPORT_SCRIPT)
        .with_context(|| format!("writing {}", script.display()))?;
    let cmd = python_cmd(
        job,
        Stage::SelfCheck,
        job.timeouts.python,
        vec![
            script.clone().into_os_string(),
            "--self-check".into(),
            "--recipe".into(),
            recipe.as_str().into(),
        ],
    );
    let mut imported = 0u8;
    runner
        .run(
            &cmd,
            &mut |l| {
                (cx.report)(Progress::Line {
                    stage: Stage::SelfCheck,
                    line: l,
                });
                imported = imported.saturating_add(10).min(90);
                (cx.report)(Progress::Stage {
                    stage: Stage::SelfCheck,
                    percent: Some(imported),
                    detail: l,
                });
            },
            cancel,
        )
        .map_err(|e| explained(e, job, msvcp140, true))
        .context("the export environment's self-check failed")?;
    cx.enter(Stage::SelfCheck, Some(100), "the environment loads");
    cx.check()?;

    // 6. Weights (and the code a recipe needs)
    let weights_dir = p.weights_of(name);
    let mut downloads: Vec<(&'static Resource, PathBuf)> = vec![(res, weights_dir.clone())];
    for extra in catalog::export_extras(res) {
        let dir = if extra.id == catalog::DEIMV2_SRC_ID {
            p.deimv2_src.clone()
        } else {
            p.tools
                .join(extra.dest.strip_prefix("tools/").unwrap_or(extra.dest))
        };
        downloads.push((extra, dir));
    }
    let missing: Vec<&(&'static Resource, PathBuf)> = downloads
        .iter()
        .filter(|(r, dir)| !manager::is_installed(r, dir))
        .collect();
    if missing.is_empty() {
        cx.enter(Stage::Weights, Some(100), "weights already downloaded");
    } else {
        let total: u64 = missing.iter().map(|(r, _)| r.size()).sum();
        let mut done = 0u64;
        for (r, dir) in missing {
            let label = r.parts.first().map_or(r.title, |p| p.file_name);
            cx.enter(Stage::Weights, Some(manager::percent(done, total)), label);
            fetcher.fetch(
                r,
                dir,
                &mut |b, _| {
                    let all = done + b;
                    let pct = (all * 100).checked_div(total).unwrap_or(0).min(100) as u8;
                    let d = format!("{label} {} of {} MB", mb(all), mb(total));
                    (cx.report)(Progress::Stage {
                        stage: Stage::Weights,
                        percent: Some(pct),
                        detail: &d,
                    });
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
            cx.check()?;
        }
    }
    cx.check()?;

    // 7. Export
    cx.enter(
        Stage::Export,
        Some(0),
        &format!("starting {}", recipe.exporter()),
    );
    std::fs::create_dir_all(&p.models)
        .with_context(|| format!("creating {}", p.models.display()))?;
    let staging = p.staging(name);
    // Held before the folder is touched (RA resources-2, -3): every early return, a cancel that
    // lands after the exporter's successful exit included, removes it, and a crash leaves an
    // unlocked marker by which the storage sweep tells it from a running export's
    // (`super::leftovers`).
    let _staging = crate::storage::Busy::hold(&staging).remove_target_on_drop();
    manager::remove_any(&staging)?;
    std::fs::create_dir_all(&staging).with_context(|| format!("creating {}", staging.display()))?;
    let work = p.work.join(name);
    let _work = RemoveOnDrop(work.clone());
    manager::remove_any(&work)?;
    // Ultralytics and RT-DETRv2 take the weights file (`.pt` / `.pth`); the Hugging Face recipes
    // the directory with `model.safetensors` + `config.json`.
    let weights_arg = if recipe.takes_file() {
        weights_dir.join(
            res.parts
                .first()
                .ok_or_else(|| anyhow!("{} has no weights", res.id))?
                .file_name,
        )
    } else {
        weights_dir.clone()
    };
    let mut args: Vec<OsString> = vec![
        script.clone().into_os_string(),
        "--recipe".into(),
        recipe.as_str().into(),
        "--name".into(),
        name.into(),
        "--family".into(),
        family.to_string().into(),
        "--weights".into(),
        weights_arg.into_os_string(),
        "--imgsz".into(),
        catalog::export_input_size(res).to_string().into(),
        "--no-openvino".into(),
        "--out-dir".into(),
        staging.clone().into_os_string(),
        "--work".into(),
        work.clone().into_os_string(),
    ];
    if recipe.needs_deimv2_source() {
        args.push("--source".into());
        args.push(p.deimv2_src.clone().into_os_string());
    }
    let cmd = python_cmd(job, Stage::Export, job.timeouts.export, args);
    let mut lines = 0usize;
    let export = runner.run(
        &cmd,
        &mut |l| {
            (cx.report)(Progress::Line {
                stage: Stage::Export,
                line: l,
            });
            lines += 1;
            // No real progress from the exporters: creep towards 90% with the output.
            let pct = u8::try_from(lines.min(45) * 2).unwrap_or(90);
            (cx.report)(Progress::Stage {
                stage: Stage::Export,
                percent: Some(pct),
                detail: l,
            });
        },
        cancel,
    );
    // The exporters' copies and intermediate files are not needed any more.
    let _ = manager::remove_any(&work);
    if let Err(e) = export {
        let _ = manager::remove_any(&staging);
        return Err(explained(e, job, msvcp140, true));
    }
    cx.check()?;

    // 8. Install
    cx.enter(Stage::Install, Some(0), "checking the output");
    let out = install_outputs(res, &staging, &p.models, &onnx_name, &yaml_name, cancel);
    let _ = manager::remove_any(&staging);
    let out = out?;
    cx.enter(Stage::Install, Some(100), "installed");
    Ok(out)
}

/// Removes a folder (the exporters' work files) when the export ends, however it ends.
struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        if let Err(e) = manager::remove_any(&self.0) {
            tracing::warn!("{e:#}; the next storage sweep removes it");
        }
    }
}

/// Room under `tools/` for a new environment of `estimate` bytes with the packages of `lock`
/// ([`manager::check_space`]). Two things take none:
/// - what is deleted before the new packages are written: the old environment and, with `remove_legacy`,
///   the YOLO26-only toolchain;
/// - the wheels an interrupted setup finished ([`UV_ARCHIVE_DIR`]), when the lock file it left is this one:
///   they are linked, not written again. Of another lock's wheels nobody knows which are of use.
fn check_room(
    job: &ExportJob,
    lock: &PackageLock,
    estimate: u64,
    remove_legacy: bool,
) -> Result<()> {
    let p = &job.paths;
    let mut there = vec![p.env.clone()];
    if remove_legacy {
        there.extend(p.legacy_dirs());
    }
    let wheels_count =
        std::fs::read_to_string(p.tools.join(LOCKFILE_NAME)).is_ok_and(|last| last == lock.text);
    if wheels_count {
        there.push(p.uv_cache.join(UV_ARCHIVE_DIR));
    }
    let need = there
        .iter()
        .fold(estimate, |n, d| n.saturating_sub(manager::dir_size(d)));
    // Clearing wheels that count frees no more than the setup then needs again.
    let advice = if p.uv_cache.is_dir() && !wheels_count {
        "try again; Clear on \"uv package cache\" (Config > Resources > Storage) is one way, and the \
         packages are then downloaded again"
    } else {
        "try again"
    };
    manager::check_space(&p.tools, need, (job.free_space)(&p.tools), advice)
        .context("setting up the Python environment needs more room")
}

/// Stages 1-4 shared by the model export and training ([`crate::resources::export::train`]): `tool:uv`
/// (downloaded and verified when missing), Python 3.13 + the virtual environment `job.paths.env`
/// and the packages of `lock` (skipped when the environment's marker matches `lock`), then on
/// Windows the Visual C++ runtime PyTorch needs. An environment that has to be built, `estimate` bytes
/// on disk, is refused before anything is fetched, run or deleted when there is no room for it
/// (`check_room`): every export and every job of the training area comes through here.
/// `remove_legacy`: delete the YOLO26-only toolchain of earlier versions while building (the export
/// environment only). Reports [`Stage::Uv`] .. [`Stage::Runtime`] and returns System32's
/// `msvcp140.dll` version once probed. The caller holds the export lock.
pub(crate) fn prepare_env(
    cx: &mut StageCtx<'_>,
    lock: &PackageLock,
    estimate: u64,
    remove_legacy: bool,
) -> Result<Option<vc_runtime::FileVersion>> {
    let (job, runner, fetcher, cancel) = (cx.job, cx.runner, cx.fetcher, cx.cancel);
    let p = &job.paths;
    let (os, arch) = (job.platform.os, job.platform.arch);
    let windows = os == "windows";
    let ready = env_ready(p, job.platform, lock);
    if !ready && let Err(e) = check_room(job, lock, estimate, remove_legacy) {
        // No stage of the toolchain is to blame.
        cx.stage = None;
        return Err(e);
    }
    // 1. uv
    let uv_res = catalog::uv_for(os, arch).ok_or_else(|| anyhow!("no uv for {os}/{arch}"))?;
    let uv = p.uv_exe(windows);
    if manager::is_installed(uv_res, &p.uv_dir) && uv.is_file() {
        cx.enter(Stage::Uv, Some(100), "uv is installed");
    } else {
        cx.enter(Stage::Uv, Some(0), uv_res.title);
        fetcher.fetch(
            uv_res,
            &p.uv_dir,
            &mut |b, t| {
                let pct = manager::percent(b, t);
                let d = format!("{} of {} MB", mb(b), mb(t));
                (cx.report)(Progress::Stage {
                    stage: Stage::Uv,
                    percent: Some(pct),
                    detail: &d,
                });
            },
            cancel,
        )?;
        if !uv.is_file() {
            bail!("{} is missing after installing uv", uv.display());
        }
    }
    cx.check()?;

    // 2 + 3. Python and the packages
    if ready {
        cx.enter(Stage::Python, Some(100), "reusing the Python environment");
        cx.enter(Stage::Packages, Some(100), "packages already installed");
    } else {
        let _ = std::fs::remove_file(p.env.join(ENV_MARKER));
        // The YOLO26-only toolchain of earlier versions (same tools, older names) is replaced.
        if remove_legacy {
            for d in p.legacy_dirs() {
                if let Err(e) = manager::remove_any(&d) {
                    tracing::warn!("removing the old export toolchain: {e:#}");
                }
            }
        }
        cx.enter(Stage::Python, Some(0), "uv python install 3.13");
        let mut py_args: Vec<&std::ffi::OsStr> = vec![
            "python".as_ref(),
            "install".as_ref(),
            PYTHON_VERSION.as_ref(),
            "--install-dir".as_ref(),
            p.python_installs.as_os_str(),
            "--no-bin".as_ref(),
        ];
        if windows {
            py_args.push("--no-registry".as_ref());
        }
        let cmd = uv_cmd(job, Stage::Python, job.timeouts.python, &py_args);
        runner
            .run(&cmd, &mut |l| python_line(cx.report, l), cancel)
            .map_err(|e| explained(e, job, None, false))?;
        cx.check()?;
        cx.enter(Stage::Python, Some(60), "uv venv");
        let cmd = uv_cmd(
            job,
            Stage::Python,
            job.timeouts.python,
            &[
                "venv".as_ref(),
                "--python".as_ref(),
                PYTHON_VERSION.as_ref(),
                "--managed-python".as_ref(),
                "--clear".as_ref(),
                p.env.as_os_str(),
            ],
        );
        runner
            .run(&cmd, &mut |l| python_line(cx.report, l), cancel)
            .map_err(|e| explained(e, job, None, false))?;
        cx.check()?;

        cx.enter(Stage::Packages, Some(0), lock.name);
        let lockfile = p.tools.join(LOCKFILE_NAME);
        std::fs::write(&lockfile, lock.text)
            .with_context(|| format!("writing {}", lockfile.display()))?;
        let python = p.env_python(windows);
        let mut args: Vec<&std::ffi::OsStr> = vec![
            "pip".as_ref(),
            "install".as_ref(),
            "--python".as_ref(),
            python.as_os_str(),
            "--require-hashes".as_ref(),
            "--no-deps".as_ref(),
            "--only-binary".as_ref(),
            ":all:".as_ref(),
            "-r".as_ref(),
            lockfile.as_os_str(),
        ];
        if let Some(backend) = lock.torch_backend {
            args.push(std::ffi::OsStr::new("--torch-backend"));
            args.push(std::ffi::OsStr::new(backend));
        }
        let cmd = uv_cmd(job, Stage::Packages, job.timeouts.packages, &args);
        let mut pp = PackagesProgress::default();
        runner
            .run(
                &cmd,
                &mut |l| {
                    (cx.report)(Progress::Line {
                        stage: Stage::Packages,
                        line: l,
                    });
                    if let Some((pct, detail)) = pp.line(l) {
                        (cx.report)(Progress::Stage {
                            stage: Stage::Packages,
                            percent: Some(pct),
                            detail: &detail,
                        });
                    }
                },
                cancel,
            )
            .map_err(|e| explained(e, job, None, false))?;
        cx.check()?;
        if !python.is_file() {
            bail!(
                "{} is missing after creating the environment",
                python.display()
            );
        }
        // The wheels are installed (copied, hard-linked or cloned); the cache is not needed. A
        // failed removal costs only disk, never the environment.
        if let Err(e) = manager::remove_any(&p.uv_cache) {
            tracing::debug!(
                "could not remove the uv cache {} after installing the packages ({e:#}); another \
                 program (an antivirus scan) may hold one of its files. Remove training \
                 environment or the export toolchain's Remove deletes it, or delete it by hand",
                p.uv_cache.display()
            );
        }
        let marker = serde_json::to_vec_pretty(&marker_for(lock)).map_err(|e| anyhow!(e))?;
        std::fs::write(p.env.join(ENV_MARKER), marker)
            .with_context(|| format!("writing the marker in {}", p.env.display()))?;
        cx.enter(Stage::Packages, Some(100), "packages installed");
    }
    cx.check()?;

    // 4. The Visual C++ runtime PyTorch needs (Windows; cheap, runs every export).
    let mut msvcp140 = None;
    if windows {
        cx.enter(Stage::Runtime, Some(0), "probing the installed runtime");
        let found = vc_runtime::ensure(job, fetcher, cx.report, cancel)?;
        msvcp140 = found
            .iter()
            .find(|f| f.name == "msvcp140.dll")
            .and_then(|f| f.system);
    } else {
        cx.enter(Stage::Runtime, Some(100), &format!("not needed on {os}"));
    }
    cx.check()?;
    Ok(msvcp140)
}

/// Check the staged `.onnx` / `.yaml`, move them into `models` and write the manifest. Files there that are
/// not ours stop it, and stay.
pub(super) fn install_outputs(
    res: &Resource,
    staging: &Path,
    models: &Path,
    onnx_name: &str,
    yaml_name: &str,
    cancel: &AtomicBool,
) -> Result<ExportOutput> {
    let onnx = staging.join(onnx_name);
    let yaml = staging.join(yaml_name);
    let onnx_len = std::fs::metadata(&onnx)
        .with_context(|| format!("the exporter wrote no {onnx_name}"))?
        .len();
    if onnx_len < 1024 {
        bail!("{onnx_name} is only {onnx_len} bytes");
    }
    let text = std::fs::read_to_string(&yaml)
        .with_context(|| format!("the exporter wrote no {yaml_name}"))?;
    let classes = class_count(&text)?;
    let want = catalog::export_class_count(res);
    if classes != want {
        bail!(
            "{yaml_name} lists {classes} classes; {} has {want}",
            res.model_name().unwrap_or(res.id)
        );
    }
    let shas = vec![manager::sha256_file(&onnx)?, manager::sha256_file(&yaml)?];
    let m = Manifest {
        id: res.id.to_string(),
        version: res.version.to_string(),
        sha256: shas,
        files: vec![onnx_name.to_string(), yaml_name.to_string()],
    };
    std::fs::create_dir_all(models).with_context(|| format!("creating {}", models.display()))?;
    for f in [&yaml, &onnx] {
        crate::fsx::sync_written(f)
            .with_context(|| format!("writing {} to the disk", f.display()))?;
    }
    // Again: somebody can have put a file there during the export.
    if let Some(why) = manager::not_ours_in_the_way(res, models, &[onnx_name, yaml_name], cancel)? {
        bail!(why);
    }
    // `.yaml` first, `.onnx` second (the `.onnx` is what makes the export "present"), the
    // manifest last; on any failure everything moved so far is undone (RS-09).
    let mut tx = InstallTx::default();
    let result = (|| -> Result<()> {
        tx.put(&yaml, &models.join(yaml_name))?;
        tx.put(&onnx, &models.join(onnx_name))?;
        #[cfg(test)]
        if FAIL_MANIFEST_RENAME.with(std::cell::Cell::get) {
            bail!("test: manifest rename fails");
        }
        manager::write_manifest(&manager::manifest_path(res, models), &m, models)
    })();
    if let Err(e) = result {
        tx.rollback();
        return Err(e.context(format!(
            "installing the exported {onnx_name} into {} failed and was rolled back; check free \
             disk space and that no other program (antivirus, an editor) holds the files, then \
             export again",
            models.display()
        )));
    }
    tx.commit();
    Ok(ExportOutput {
        onnx: models.join(onnx_name),
        yaml: models.join(yaml_name),
        classes,
    })
}

#[cfg(test)]
thread_local! {
    /// Make [`install_outputs`] fail at its last step (RS-09 test).
    pub(super) static FAIL_MANIFEST_RENAME: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Files moved into the models directory by [`install_outputs`], undone on failure: each
/// replaced file is first renamed aside (`.<name>.old-<pid>`) and restored by [`Self::rollback`].
#[derive(Default)]
struct InstallTx {
    /// (destination, the previous file renamed aside, if there was one)
    moved: Vec<(PathBuf, Option<PathBuf>)>,
}

impl InstallTx {
    /// Move `src` to `dst`, keeping a previous `dst` aside.
    fn put(&mut self, src: &Path, dst: &Path) -> Result<()> {
        let aside = if std::fs::symlink_metadata(dst).is_ok() {
            let a = manager::set_aside_path(dst)
                .with_context(|| format!("{} has no file name", dst.display()))?;
            let _ = std::fs::remove_file(&a);
            crate::fsx::rename_waiting(dst, &a)
                .with_context(|| format!("replacing {}", dst.display()))?;
            Some(a)
        } else {
            None
        };
        if let Err(e) = crate::fsx::rename_waiting(src, dst) {
            if let Some(a) = &aside {
                let _ = crate::fsx::rename_waiting(a, dst);
            }
            return Err(e).with_context(|| format!("moving to {}", dst.display()));
        }
        self.moved.push((dst.to_path_buf(), aside));
        Ok(())
    }

    /// Remove what was moved in and restore the previous files, newest first.
    fn rollback(&mut self) {
        for (dst, aside) in self.moved.drain(..).rev() {
            let _ = std::fs::remove_file(&dst);
            if let Some(a) = aside
                && let Err(e) = crate::fsx::rename_waiting(&a, &dst)
            {
                tracing::warn!(
                    "could not restore {} from {}: {e}",
                    dst.display(),
                    a.display()
                );
            }
        }
    }

    /// Delete the previous files.
    fn commit(&mut self) {
        for (_, aside) in self.moved.drain(..) {
            if let Some(a) = aside {
                let _ = std::fs::remove_file(a);
            }
        }
    }
}

/// Number of names in a `NAMES:` class file.
pub(super) fn class_count(text: &str) -> Result<usize> {
    #[derive(Deserialize)]
    struct Names {
        #[serde(rename = "NAMES")]
        names: Vec<String>,
    }
    let n: Names = serde_yaml_ng::from_str(text).context("parsing the class file")?;
    Ok(n.names.len())
}
