//! A request made into a job: [`scoped_job`] decides its frames, classes and model, and
//! [`plan_job`] adds the gates of a real run (the GPU, SAM 3's access, the downloads, a model's
//! licence). [`plan_autolabel`] and [`plan_after_import`] use both, [`preview_autolabel`] only the
//! first.

#[cfg(test)]
use super::tests_gpu;
use super::{
    AutolabelJob, AutolabelRequest, DEFAULT_LIMIT, FrameFilter, MAX_LIMIT, MISSING_THRESHOLD,
    memory, models, preview, run_classes, synonyms, without_hidden,
};
use crate::cli::shown::ShownCommand;
use crate::config::Config;
use crate::resources::catalog::{self as res_catalog, Platform, Resource};
use crate::resources::export::train::{self as env, TrainPaths};
use crate::resources::hf_token::{self, Lookup};
use crate::training::capability::Capability;
use anyhow::{Result, bail};
use std::path::Path;

/// Why a SAM 3 run could not get its weights, with what to do; None when it can: every file is on
/// disk (`parts_on_disk`: adopted by hash, nothing is downloaded), or there is a token to try.
/// Whether that token has access only the download can tell.
fn sam3_problem(parts_on_disk: bool, lookup: &Lookup, login: &ShownCommand) -> Option<String> {
    if parts_on_disk || lookup.token().is_some() {
        return None;
    }
    let why = lookup
        .problem()
        .unwrap_or_else(|| "No Hugging Face token is set up".to_string());
    let gated = res_catalog::gated(res_catalog::SAM3_ID)?;
    Some(format!(
        "SAM 3 is not installed, and its download needs a Hugging Face login. {why}. Request access \
         on {} ({}), then sign in: {} ({}). Then rerun with --allow-large, or download it from the \
         Auto-label tab's SAM 3 panel",
        gated.repo_url, gated.license, login.command, login.note,
    ))
}

/// The part of a plan that decides a run's frames, and what the preview shares with the run: no
/// GPU, login or download gate applies. A `missing_only` run looks at every status and every frame
/// of the folder (`status=any`, `source=all`: the job keeps
/// [`triage::missing_scope`](super::triage::missing_scope); the default `unreviewed`, or the Review
/// tab's `source=queue`, would miss the reviewed frames), and the default limit and threshold
/// become [`MAX_LIMIT`] and [`MISSING_THRESHOLD`] (any other value is used as given). Fails on a
/// bad filter or an unknown class or model; whether the folder is there is asked by its users.
fn scoped_job(config: &Config, mut request: AutolabelRequest) -> Result<AutolabelJob> {
    request.validate()?;
    if request.missing_only {
        let query = &mut request.frames.query;
        query.insert("status".into(), "any".into());
        query.insert("source".into(), "all".into());
        if request.frames.limit == DEFAULT_LIMIT {
            request.frames.limit = MAX_LIMIT;
        }
        if (request.threshold - models::DEFAULT_THRESHOLD).abs() < f32::EPSILON {
            request.threshold = MISSING_THRESHOLD;
        }
    }
    let classes = without_hidden(
        run_classes(&config.collect.classes, request.classes.as_deref())?,
        &config.collect.hidden_classes,
    )?;
    let mut model = None;
    if let Some(m) = &request.with_model {
        if let Some(d) = &request.device {
            request.device = Some(models::canonical_device(d)?);
        }
        model = Some(models::resolve(config, m, request.device.as_deref())?);
    }
    let id = super::super::service::new_run_id();
    Ok(AutolabelJob {
        work: super::super::training_dir(config)
            .join("autolabel")
            .join(&id),
        id,
        dataset_dir: config.collect.resolved_review_dir(&config.data_root()),
        dataset_absent: config.collect.review_absent(),
        synonyms: synonyms(&classes, &config.training.synonyms),
        classes,
        request,
        paths: TrainPaths::for_config(config),
        platform: Platform::current(),
        accelerator: None,
        timeout: config.training.timeout(),
        config: Box::new(config.clone()),
        model,
        detector: None,
        config_writer: None,
        after: None,
        finish: None,
        headroom: super::super::commit::now,
    })
}

/// What a run of `request` on `config` would do: the frames it takes and leaves out, a rough time
/// ([`preview::AutolabelPreview`]). Reads every sidecar of the folder and writes nothing. Unlike
/// [`plan_autolabel`] it does not care whether this machine can run it.
pub fn preview_autolabel(
    config: &Config,
    request: AutolabelRequest,
) -> Result<preview::AutolabelPreview> {
    let job = scoped_job(config, request)?;
    let mut p = job.preview()?;
    if job.request.with_model.is_none()
        && let Some(a) = preview_accelerator(job.request.gpu.as_deref())
    {
        // First: a run that cannot load matters more than anything about its frames.
        let gpu = gpu_notes(&job.request, &job.classes, &a);
        p.warnings.splice(0..0, gpu);
    }
    if let Some(m) = commit_preview(&job.request, &job.classes, (job.headroom)().as_ref()) {
        p.warnings.insert(0, commit_line(&m));
        p.memory = Some(m);
    }
    Ok(p)
}

/// The GPU a preview judges the labelers against: this machine's, except in tests, where it is
/// the one the test's thread set ([`tests_gpu::set`], none by default), so no test depends on
/// the host.
fn preview_accelerator(gpu: Option<&str>) -> Option<super::super::capability::Accelerator> {
    #[cfg(test)]
    {
        let _ = gpu;
        tests_gpu::get()
    }
    #[cfg(not(test))]
    {
        super::super::capability_now()
            .resolve_gpu(gpu)
            .ok()
            .flatten()
    }
}

/// What the preview says when a labelers run of `request` on `classes` would be refused for host
/// memory now ([`memory::commit_need`], [`super::super::commit::refusal`] with `reading`); None
/// when it fits, for a run with a model, or without a reading (always off Windows). The run reads
/// the memory again when it starts.
pub fn commit_note(
    request: &AutolabelRequest,
    classes: &[String],
    reading: Option<&super::super::commit::Headroom>,
) -> Option<String> {
    commit_preview(request, classes, reading).map(|m| commit_line(&m))
}

/// [`commit_note`] as the refusal and the checkbox's words ([`super::super::commit::Preview`]).
pub fn commit_preview(
    request: &AutolabelRequest,
    classes: &[String],
    reading: Option<&super::super::commit::Headroom>,
) -> Option<super::super::commit::Preview> {
    super::super::commit::preview(&memory::commit_need(request, classes)?, reading)
}

/// The preview's warning of `m`.
fn commit_line(m: &super::super::commit::Preview) -> String {
    format!(
        "This run would be refused if it started now: {} The memory is read again when it starts.",
        m.refusal
    )
}

/// What the preview and the run say about the labelers' GPU `a` for a run on `classes`: a labeler the card cannot hold
/// ([`memory::too_big`], which [`plan_autolabel`] refuses) or too little free memory now
/// ([`memory::gpu_warning`]).
pub fn gpu_notes(
    request: &AutolabelRequest,
    classes: &[String],
    a: &super::super::capability::Accelerator,
) -> Vec<String> {
    if let Some(e) = memory::too_big(request, classes, a.memory_mb(), &a.choice_label()) {
        return vec![format!("This run would be refused: {e}.")];
    }
    memory::gpu_warning(request, classes, a)
        .into_iter()
        .collect()
}

/// Plan an auto-label run of `request` on `config`, the config file at `config_path` (fails fast
/// on a bad filter, an unknown model, a missing folder under review, a missing GPU, SAM 3 with no way
/// to get it, or a large download that was not allowed; [`scoped_job`] says what a `missing_only` run
/// changes).
pub fn plan_autolabel(
    config: &Config,
    config_path: &Path,
    request: AutolabelRequest,
    cap: &Capability,
) -> Result<AutolabelJob> {
    let job = scoped_job(config, request)?;
    job.check_folder()?;
    plan_job(config, config_path, job, cap)
}

/// [`plan_autolabel`] of the run an import chains ([`follow_import`]): it works on the import's
/// folder, which the import may still have to make, so the folder is asked for when the run starts.
pub fn plan_after_import(
    config: &Config,
    config_path: &Path,
    request: AutolabelRequest,
    cap: &Capability,
    import: &super::super::import::job::ImportJob,
) -> Result<AutolabelJob> {
    let mut job = plan_job(config, config_path, scoped_job(config, request)?, cap)?;
    follow_import(&mut job, import);
    Ok(job)
}

/// The gates of a real run on `job`: the model's install, the GPU, SAM 3's access, the downloads.
fn plan_job(
    config: &Config,
    config_path: &Path,
    mut job: AutolabelJob,
    cap: &Capability,
) -> Result<AutolabelJob> {
    let allow_large = job.request.allow_large || config.allow_large_downloads;
    job.accelerator.clone_from(&cap.accelerator);
    if let Some(plan) = &job.model {
        check_model_install(config, plan, allow_large, job.request.confirm_license)?;
    } else {
        let paths = &job.paths;
        let request = &mut job.request;
        // A chosen GPU: its device and its lane's environment.
        let Some(a) = &cap.resolve_gpu(request.gpu.as_deref())? else {
            bail!(
                "the auto-labelers need an NVIDIA GPU (Windows / Linux) or Apple silicon: {}; \
                 re-label with a trained model instead (--with-model <name>)",
                cap.summary()
            );
        };
        if request.sam3
            && let Some(problem) = sam3_problem(
                hf_token::sam3_ready(paths) || hf_token::sam3_parts_present(paths),
                &hf_token::lookup(&config.data_root()),
                &hf_token::login_command_for(config_path),
            )
        {
            bail!(problem);
        }
        if !env::train_env_ready(paths, job.platform, a.lane()) && !allow_large {
            let (dl, _) = a.lane().estimate();
            bail!(
                "the auto-labelers run in the training environment (about {} download); rerun \
                 with --allow-large (Train area: tick the download confirmation)",
                res_catalog::format_size(dl)
            );
        }
        let list: Vec<(&'static Resource, std::path::PathBuf)> = request
            .resources()
            .into_iter()
            .map(|r| (r, super::super::pyenv::weights_dir(paths, r)))
            .collect();
        super::super::pyenv::check_large(&list, allow_large)?;
        if let Some(e) = memory::too_big(request, &job.classes, a.memory_mb(), &a.choice_label()) {
            bail!(e);
        }
        if let Some(w) = memory::gpu_warning(request, &job.classes, a) {
            tracing::warn!("auto-label: {w}");
        }
        request.gpu =
            super::super::capability::gpu_arg(request.gpu.as_deref())?.map(|_| a.device_arg());
        job.accelerator = Some(a.clone());
    }
    job.request.allow_large = allow_large;
    Ok(job)
}

/// [`super::super::task::Task::skip_reason`] of a run after an import that wrote no frame.
pub const NO_NEW_FRAMES: &str =
    "not run: the import wrote no new frames (all were imported before)";

/// Make `job` label exactly the frames of `import`, after it ([`plan_after_import`]):
/// that import's folder, its frames whatever their review status (`import=<id>, status=any,
/// source=all`), at most as many as it imports (capped at [`MAX_LIMIT`]). The labelers' marker
/// still skips frames they looked at already (`again` is not set).
pub(super) fn follow_import(job: &mut AutolabelJob, import: &super::super::import::job::ImportJob) {
    job.after = Some(import.id.clone());
    job.dataset_dir = import.dataset_dir.clone();
    job.dataset_absent = import.dataset_absent;
    job.request.frames = FrameFilter {
        query: [
            ("import".to_string(), import.id.clone()),
            ("status".to_string(), "any".to_string()),
            ("source".to_string(), "all".to_string()),
        ]
        .into(),
        limit: import.request.frames.clamp(1, MAX_LIMIT),
        zone: None,
    };
}

/// The gates of a catalog model a run installs or adds: an export this platform cannot run, a
/// large download not allowed, a restrictive licence not confirmed.
fn check_model_install(
    config: &Config,
    plan: &models::ModelPlan,
    allow_large: bool,
    confirm_license: bool,
) -> Result<()> {
    let Some(res) = plan.resource() else {
        return Ok(());
    };
    let platform = Platform::current();
    if let Some(lic) = &plan.restricted
        && !confirm_license
    {
        bail!(
            "{} is licensed {lic}; confirm that your use is covered (Train area: tick the \
             licence confirmation; CLI: --confirm-license)",
            res.title
        );
    }
    if plan.install == Some(models::Install::Export)
        && let Some(why) = crate::resources::export::unsupported_reason(platform.os, platform.arch)
    {
        bail!("{} has to be exported on this machine: {why}", res.title);
    }
    if plan.install.is_some() && !allow_large {
        let ready = crate::resources::export::toolchain_state(
            &crate::resources::export::Paths::for_config(config),
            platform,
        )
        .ready();
        let toolchain = (plan.install == Some(models::Install::Export) && !ready)
            .then(|| res_catalog::toolchain_estimate(platform.os, platform.arch))
            .flatten();
        if res.is_large() || (plan.install == Some(models::Install::Export) && !ready) {
            bail!(
                "installing {} downloads {}{}; allow the large download (Train area: tick \
                 the download confirmation; CLI: --allow-large)",
                res.title,
                res_catalog::format_size(res.size()),
                toolchain.map_or_else(String::new, |t| format!(
                    " plus the export toolchain ({}, once)",
                    res_catalog::format_size(t.download)
                ))
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
