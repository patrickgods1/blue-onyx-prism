//! The stage machine: [`run_export`] runs uv -> Python -> packages -> Visual C++ runtime ->
//! self-check -> weights -> export -> install over the two seams, reporting [`Progress`] and honoring cancellation. Installing the
//! outputs is all-or-nothing (previous files are restored on failure).

use super::*;

/// One export to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportJob {
    pub resource: &'static Resource,
    pub paths: Paths,
    pub platform: Platform,
    pub timeouts: Timeouts,
    /// Where the system's Visual C++ runtime DLLs are probed on Windows (`%SystemRoot%\System32`;
    /// None: treated as absent). Tests point it at a directory of their own.
    pub system_dir: Option<PathBuf>,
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
            task: "export",
        }
    }
}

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

/// Run every stage of `job` (see the module docs). Progress and child output go to `report`.
pub(crate) fn run_export(
    job: &ExportJob,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(Progress<'_>),
    cancel: &AtomicBool,
) -> Result<ExportOutput, ExportError> {
    let mut stage: Option<Stage> = None;
    let result = run_stages(job, runner, fetcher, report, cancel, &mut stage);
    result.map_err(|e| ExportError::from_run(&e, stage, cancel))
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

fn run_stages(
    job: &ExportJob,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(Progress<'_>),
    cancel: &AtomicBool,
    current: &mut Option<Stage>,
) -> Result<ExportOutput> {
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
    let check = |cancel: &AtomicBool| -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            Err(anyhow!(Cancelled))
        } else {
            Ok(())
        }
    };
    macro_rules! enter {
        ($stage:expr, $pct:expr, $detail:expr) => {{
            *current = Some($stage);
            report(Progress::Stage {
                stage: $stage,
                percent: $pct,
                detail: $detail,
            });
        }};
    }

    std::fs::create_dir_all(&p.tools).with_context(|| format!("creating {}", p.tools.display()))?;
    enter!(Stage::Uv, None, "checking the toolchain");
    let _lock = ExportLock::acquire(&p.lock_file(), cancel, job.timeouts.lock_wait, || {
        tracing::info!(
            "another process is exporting a model; waiting up to {} min",
            job.timeouts.lock_wait.as_secs() / 60
        );
    })?;

    // uv writes the environment, not the download manager, so its space is asked for here. What an
    // older or unfinished one holds is freed or used again.
    if !env_ready(p, job.platform, &lock)
        && let Some(free) = fetcher.free_space(&p.tools)
        && let Some(estimate) = catalog::toolchain_estimate(os, arch)
    {
        let there = manager::dir_size(&p.env).saturating_add(manager::dir_size(&p.uv_cache));
        let needed = estimate.disk.saturating_sub(there);
        manager::check_space(&p.tools, needed, Some(free), "export again")?;
    }

    // 1-4. uv, Python, the packages, the Visual C++ runtime
    let msvcp140 = prepare_env(job, &lock, true, runner, fetcher, report, cancel, current)?;
    check(cancel)?;

    // 5. Self-check: import what the recipe needs (a broken library fails here in seconds).
    enter!(
        Stage::SelfCheck,
        Some(0),
        &format!("importing what {} needs", recipe.exporter())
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
                report(Progress::Line {
                    stage: Stage::SelfCheck,
                    line: l,
                });
                imported = imported.saturating_add(10).min(90);
                report(Progress::Stage {
                    stage: Stage::SelfCheck,
                    percent: Some(imported),
                    detail: l,
                });
            },
            cancel,
        )
        .map_err(|e| explained(e, job, msvcp140, true))
        .context("the export environment's self-check failed")?;
    enter!(Stage::SelfCheck, Some(100), "the environment loads");
    check(cancel)?;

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
        enter!(Stage::Weights, Some(100), "weights already downloaded");
    } else {
        let total: u64 = missing.iter().map(|(r, _)| r.size()).sum();
        let mut done = 0u64;
        for (r, dir) in missing {
            let label = r.parts.first().map_or(r.title, |p| p.file_name);
            enter!(Stage::Weights, Some(manager::percent(done, total)), label);
            fetcher.fetch(
                r,
                dir,
                &mut |b, _| {
                    let all = done + b;
                    let pct = (all * 100).checked_div(total).unwrap_or(0).min(100) as u8;
                    let d = format!("{label} {} of {} MB", mb(all), mb(total));
                    report(Progress::Stage {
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
            check(cancel)?;
        }
    }
    check(cancel)?;

    // 7. Export
    enter!(
        Stage::Export,
        Some(0),
        &format!("starting {}", recipe.exporter())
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
            report(Progress::Line {
                stage: Stage::Export,
                line: l,
            });
            lines += 1;
            // No real progress from the exporters: creep towards 90% with the output.
            let pct = u8::try_from(lines.min(45) * 2).unwrap_or(90);
            report(Progress::Stage {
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
    check(cancel)?;

    // 8. Install
    enter!(Stage::Install, Some(0), "checking the output");
    let out = install_outputs(res, &staging, &p.models, &onnx_name, &yaml_name);
    let _ = manager::remove_any(&staging);
    let out = out?;
    enter!(Stage::Install, Some(100), "installed");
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

/// Stages 1-4 shared by the model export and training ([`crate::resources::export::train`]): `tool:uv`
/// (downloaded and verified when missing), Python 3.13 + the virtual environment `job.paths.env`
/// and the packages of `lock` (skipped when the environment's marker matches `lock`), then on
/// Windows the Visual C++ runtime PyTorch needs. `remove_legacy`: delete the YOLO26-only
/// toolchain of earlier versions while building (the export environment only). Reports
/// [`Stage::Uv`] .. [`Stage::Runtime`] and returns System32's `msvcp140.dll` version once probed.
/// The caller holds the export lock.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_env(
    job: &ExportJob,
    lock: &PackageLock,
    remove_legacy: bool,
    runner: &dyn CommandRunner,
    fetcher: &dyn Fetcher,
    report: &mut dyn FnMut(Progress<'_>),
    cancel: &AtomicBool,
    current: &mut Option<Stage>,
) -> Result<Option<vc_runtime::FileVersion>> {
    let p = &job.paths;
    let (os, arch) = (job.platform.os, job.platform.arch);
    let windows = os == "windows";
    let check = |cancel: &AtomicBool| -> Result<()> {
        if cancel.load(Ordering::Relaxed) {
            Err(anyhow!(Cancelled))
        } else {
            Ok(())
        }
    };
    macro_rules! enter {
        ($stage:expr, $pct:expr, $detail:expr) => {{
            *current = Some($stage);
            report(Progress::Stage {
                stage: $stage,
                percent: $pct,
                detail: $detail,
            });
        }};
    }
    // 1. uv
    let uv_res = catalog::uv_for(os, arch).ok_or_else(|| anyhow!("no uv for {os}/{arch}"))?;
    let uv = p.uv_exe(windows);
    if manager::is_installed(uv_res, &p.uv_dir) && uv.is_file() {
        enter!(Stage::Uv, Some(100), "uv is installed");
    } else {
        enter!(Stage::Uv, Some(0), uv_res.title);
        fetcher.fetch(
            uv_res,
            &p.uv_dir,
            &mut |b, t| {
                let pct = manager::percent(b, t);
                let d = format!("{} of {} MB", mb(b), mb(t));
                report(Progress::Stage {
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
    check(cancel)?;

    // 2 + 3. Python and the packages
    if env_ready(p, job.platform, lock) {
        enter!(Stage::Python, Some(100), "reusing the Python environment");
        enter!(Stage::Packages, Some(100), "packages already installed");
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
        enter!(Stage::Python, Some(0), "uv python install 3.13");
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
            .run(&cmd, &mut |l| python_line(report, l), cancel)
            .map_err(|e| explained(e, job, None, false))?;
        check(cancel)?;
        enter!(Stage::Python, Some(60), "uv venv");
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
            .run(&cmd, &mut |l| python_line(report, l), cancel)
            .map_err(|e| explained(e, job, None, false))?;
        check(cancel)?;

        enter!(Stage::Packages, Some(0), lock.name);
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
                    report(Progress::Line {
                        stage: Stage::Packages,
                        line: l,
                    });
                    if let Some((pct, detail)) = pp.line(l) {
                        report(Progress::Stage {
                            stage: Stage::Packages,
                            percent: Some(pct),
                            detail: &detail,
                        });
                    }
                },
                cancel,
            )
            .map_err(|e| explained(e, job, None, false))?;
        check(cancel)?;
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
        enter!(Stage::Packages, Some(100), "packages installed");
    }
    check(cancel)?;

    // 4. The Visual C++ runtime PyTorch needs (Windows; cheap, runs every export).
    let mut msvcp140 = None;
    if windows {
        enter!(Stage::Runtime, Some(0), "probing the installed runtime");
        let found = vc_runtime::ensure(job, fetcher, report, cancel)?;
        msvcp140 = found
            .iter()
            .find(|f| f.name == "msvcp140.dll")
            .and_then(|f| f.system);
    } else {
        enter!(Stage::Runtime, Some(100), &format!("not needed on {os}"));
    }
    check(cancel)?;
    Ok(msvcp140)
}

/// Check the staged `.onnx` / `.yaml`, move them into `models` and write the manifest.
pub(super) fn install_outputs(
    res: &Resource,
    staging: &Path,
    models: &Path,
    onnx_name: &str,
    yaml_name: &str,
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
    let path = manager::manifest_path(res, models);
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(&m).map_err(|e| anyhow!(e))?)
        .with_context(|| format!("writing {}", tmp.display()))?;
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
        std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))
    })();
    if let Err(e) = result {
        tx.rollback();
        let _ = std::fs::remove_file(&tmp);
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
        let name = dst
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let parent = dst.parent().unwrap_or(Path::new("."));
        let aside = if std::fs::symlink_metadata(dst).is_ok() {
            let a = parent.join(format!(".{name}.old-{}", std::process::id()));
            let _ = std::fs::remove_file(&a);
            std::fs::rename(dst, &a).with_context(|| format!("replacing {}", dst.display()))?;
            Some(a)
        } else {
            None
        };
        if let Err(e) = std::fs::rename(src, dst) {
            if let Some(a) = &aside {
                let _ = std::fs::rename(a, dst);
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
                && let Err(e) = std::fs::rename(&a, &dst)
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
