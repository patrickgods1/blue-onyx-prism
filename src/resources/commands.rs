//! `fetch` and `list-resources` subcommands, on top of the resolver and the download manager.
//! `fetch --resource model:<name>` of an exportable model (`yolov8n`, `rfdetr-large`, `deimv2-s`,
//! ...) runs the model export ([`super::export`]) instead of a download.

use super::catalog::{self, Resource, ResourceKind};
use super::manager::{self, Job, ManagerOptions};
use super::resolve::{self, Installed, Resolution};
use crate::backend::detect::HardwareInfo;
use crate::config::Config;
use anyhow::{Result, bail};
use std::fmt::Write as _;
use std::path::Path;

/// What `fetch` should download.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FetchRequest {
    /// Everything the config needs (also the default when nothing else is asked for).
    pub for_config: bool,
    /// Resource ids.
    pub resources: Vec<String>,
    /// Every resource of this platform.
    pub all_for_platform: bool,
    /// Allow downloads over the large threshold (or config `allow_large_downloads`).
    pub allow_large: bool,
}

/// The jobs for `req`, plus notes to print (skipped large downloads, model errors).
pub fn fetch_jobs(
    config: &Config,
    hw: &HardwareInfo,
    installed: &Installed,
    root: &Path,
    req: &FetchRequest,
) -> Result<(Vec<Job>, Vec<String>)> {
    let allow_large = req.allow_large || config.allow_large_downloads;
    let mut jobs: Vec<Job> = Vec::new();
    let mut notes = Vec::new();
    let push = |jobs: &mut Vec<Job>, job: Job| {
        if !jobs.iter().any(|j| j.key() == job.key()) {
            jobs.push(job);
        }
    };
    let models_dir = config.data_path(&config.models_dir);
    let no_ort_active = installed.active_ort.is_none() && !installed.ort_pinned;

    if req.for_config || (req.resources.is_empty() && !req.all_for_platform) {
        let cfg = Config {
            allow_large_downloads: allow_large,
            ..config.clone()
        };
        let r = resolve::needed(&cfg, hw, installed);
        for m in &r.models {
            if let Some(e) = &m.error {
                notes.push(format!("model '{}': {e}", m.model));
            }
            if let Some(n) = &m.note {
                notes.push(format!("model '{}': {n}", m.model));
            }
        }
        for n in &r.optional {
            notes.push(format!(
                "skipped {} ({}) for {}: pass --allow-large to download it",
                n.id(),
                catalog::format_size(n.size()),
                n.blocking_models.join(", ")
            ));
        }
        for j in manager::jobs_for(&r, &r.needs, root) {
            push(&mut jobs, j);
        }
    }
    for id in &req.resources {
        let Some(res) = catalog::find(id, &hw.os, &hw.arch) else {
            let ids: Vec<&str> = catalog::for_platform(&hw.os, &hw.arch)
                .map(|r| r.id)
                .collect();
            bail!(
                "unknown resource '{id}' for {}/{}; available: {}",
                hw.os,
                hw.arch,
                ids.join(", ")
            );
        };
        // Exports run after the downloads (see `fetch`), never as a download job.
        if res.kind == ResourceKind::ExportModel {
            continue;
        }
        // Naming a large resource explicitly is the opt-in (like --allow-large).
        if res.is_large() && !allow_large {
            notes.push(format!(
                "{} is {} ({})",
                res.id,
                catalog::format_size(res.size()),
                res.license
            ));
        }
        push(&mut jobs, job_for(res, root, &models_dir, no_ort_active));
    }
    if req.all_for_platform {
        let auto = crate::setup_onnxruntime::auto_flavor(hw);
        // Benchmark image sets are not part of a deployment; name them (`bench:<id>`) to fetch.
        // Model exports (and their toolchain) run code: only when named.
        for res in catalog::for_platform(&hw.os, &hw.arch).filter(|r| {
            !matches!(
                r.kind,
                ResourceKind::BenchImages | ResourceKind::ExportModel | ResourceKind::Tool
            )
        }) {
            if res.is_large() && !allow_large {
                notes.push(format!(
                    "skipped {} ({}): pass --allow-large to download it",
                    res.id,
                    catalog::format_size(res.size())
                ));
                continue;
            }
            let activate = no_ort_active && res.flavor() == Some(auto);
            push(&mut jobs, job_for(res, root, &models_dir, activate));
        }
    }
    Ok((jobs, notes))
}

fn job_for(res: &'static Resource, root: &Path, models_dir: &Path, activate: bool) -> Job {
    match res.kind {
        ResourceKind::Model => Job::into_dir(res, models_dir.to_path_buf()),
        _ => Job {
            activate_ort: activate && res.flavor().is_some(),
            ..Job::new(res, root)
        },
    }
}

/// Exportable models named in `req` (`model:yolo26s`, `model:deimv2-n`).
pub fn requested_exports(req: &FetchRequest, os: &str, arch: &str) -> Vec<&'static Resource> {
    let mut out: Vec<&'static Resource> = Vec::new();
    for id in &req.resources {
        if let Some(r) = catalog::find(id, os, arch).filter(|r| r.kind == ResourceKind::ExportModel)
            && !out.iter().any(|o| o.id == r.id)
        {
            out.push(r);
        }
    }
    out
}

/// Whether exporting `res` runs the exporter (uv and Python): a model with an export recipe. A
/// training base pin (`train-base:*`) is refused by the export before anything starts.
pub fn runs_exporter(res: &Resource) -> bool {
    res.model_name().is_some() && catalog::export_recipe(res).is_some()
}

/// Export `res` now (CLI). The toolchain download needs `allow_large` unless it is installed.
pub fn export_model(config: &Config, res: &'static Resource, allow_large: bool) -> Result<()> {
    use super::export;
    let platform = catalog::Platform::current();
    let paths = export::Paths::for_config(config);
    if export::is_exported(res, &paths.models) {
        println!(
            "{} is already exported in {} (remove the .onnx to export it again)",
            res.title,
            paths.models.display()
        );
        return Ok(());
    }
    if let Some(why) = export::unsupported_reason(platform.os, platform.arch) {
        bail!(why);
    }
    let toolchain = export::toolchain_state(&paths, platform);
    if !toolchain.ready() && !allow_large {
        let cost =
            catalog::toolchain_estimate(platform.os, platform.arch).map_or_else(String::new, |e| {
                format!(
                    " (~{} download, ~{} on disk)",
                    catalog::format_size(e.download),
                    catalog::format_size(e.disk)
                )
            });
        bail!(
            "exporting {} first sets up the export toolchain in {}{cost} and runs {} ({}); pass \
             --allow-large to go ahead",
            res.id,
            paths.tools.display(),
            catalog::export_recipe(res).map_or("the exporter", |r| r.exporter()),
            res.license
        );
    }
    if let Some(r) = catalog::export_recipe(res) {
        println!("note: {}", r.notice());
    }
    println!(
        "Exporting {} into {} (toolchain in {}):",
        res.title,
        paths.models.display(),
        paths.tools.display()
    );
    let fetcher = export::cli_fetcher(&config.data_root());
    let started = std::time::Instant::now();
    let out = export::export_now(
        &export::ExportJob::new(res, paths),
        &export::SystemRunner,
        &fetcher,
        true,
    )?;
    let family = match res.provides {
        catalog::Provides::Model { family, .. } => family.to_string(),
        _ => "auto".to_string(),
    };
    println!(
        "Exported {} in {:.0} s: {} and {} ({} classes). Add it on the Config page (Add to \
         config) or to `models`: {{\"name\": \"{}\", \"path\": \"models/{}\", \"family\": \"{family}\"}}",
        res.title,
        started.elapsed().as_secs_f64(),
        out.onnx.display(),
        out.yaml.display(),
        out.classes,
        res.model_name().unwrap_or_default(),
        out.onnx
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    );
    Ok(())
}

/// Why `fetch` of what the config needs leaves our OpenVINO out: `OPENVINO_INSTALL_DIR` names one here.
/// The service may have another environment than this shell.
fn variable_note(config: &Config, root: &Path, req: &FetchRequest) -> Option<String> {
    use crate::backend::libs;
    let for_config = req.for_config || (req.resources.is_empty() && !req.all_for_platform);
    let ours = root.join(libs::BUNDLED_DIR_NAME);
    libs::openvino_dir_instead_of(&ours)
        .filter(|dir| {
            for_config && config.usable_openvino_dir().is_none() && libs::holds_openvino(dir)
        })
        .map(|dir| {
            format!(
                "{} names {}, so OpenVINO would not be downloaded; if the service does not have \
                 this variable, unset it and run this again",
                libs::ENV_INSTALL_DIR,
                dir.display()
            )
        })
}

/// Run `fetch`: resolve, download with progress bars, mark the wanted ORT flavor active, then run
/// the model exports that were named.
pub fn fetch(config: &Config, req: &FetchRequest) -> Result<()> {
    let root = resolve::download_root(config);
    let hw = crate::backend::detect::hardware();
    let installed = resolve::detect_installed(config, &root, None);
    let exports = requested_exports(req, &hw.os, &hw.arch);
    let (jobs, notes) = fetch_jobs(config, hw, &installed, &root, req)?;
    for n in notes.iter().chain(&variable_note(config, &root, req)) {
        println!("note: {n}");
    }
    let mut end = Ok(());
    if jobs.is_empty() {
        if exports.is_empty() {
            println!("Nothing to download.");
        }
    } else {
        let total: u64 = jobs.iter().map(|j| j.resource.size()).sum();
        println!(
            "Fetching {} resource(s), up to {}:",
            jobs.len(),
            catalog::format_size(total)
        );
        for j in &jobs {
            println!("  {} -> {}", j.resource.describe(), j.target.display());
        }
        let mut opts = ManagerOptions::new(&root);
        opts.on_progress = Some(manager::cli_progress());
        let (statuses, ended) = manager::install_each(opts, jobs.clone());
        end = ended;
        let came = |j: &&Job| {
            let mut all = statuses.iter();
            all.any(|s| s.key == j.key() && s.state == manager::State::Installed)
        };
        for j in jobs.iter().filter(came) {
            if let Some(note) = super::extract::install_note(j.resource) {
                println!("note: {note}");
            }
        }
    }
    // A download that failed does not keep the rest from being done.
    both(end, after_downloads(config, req, hw, &root, exports))
}

/// The errors of two steps of a command, the second of which ran although the first had failed.
pub fn both(first: Result<()>, second: Result<()>) -> Result<()> {
    match (first, second) {
        (Err(a), Err(b)) => bail!("{a:#}; {b:#}"),
        (a, b) => a.and(b),
    }
}

/// The rest of [`fetch`]: the active flavor and the `exports` that were named.
fn after_downloads(
    config: &Config,
    req: &FetchRequest,
    hw: &HardwareInfo,
    root: &Path,
    exports: Vec<&'static Resource>,
) -> Result<()> {
    // The config's ORT flavor may already be installed but inactive.
    if req.for_config || (req.resources.is_empty() && !req.all_for_platform) {
        let installed = resolve::detect_installed(config, root, None);
        let cfg = Config {
            allow_large_downloads: req.allow_large || config.allow_large_downloads,
            ..config.clone()
        };
        let r = resolve::needed(&cfg, hw, &installed);
        if let Some(f) = manager::apply_ort_activation(&r, root)? {
            println!("ONNX Runtime flavor '{f}' marked active (used from the next start)");
        }
    }
    let allow_large = req.allow_large || config.allow_large_downloads;
    for res in exports {
        export_model(config, res, allow_large)?;
    }
    Ok(())
}

/// `list-resources` as text.
pub fn list_resources(config: &Config, hw: &HardwareInfo, installed: &Installed) -> String {
    let r: Resolution = resolve::needed(config, hw, installed);
    let mut out = String::new();
    let _ = writeln!(out, "Resources for {}/{}:", hw.os, hw.arch);
    let _ = writeln!(out, "  {:<24} {:>8}  {:<28} TITLE", "ID", "SIZE", "STATE");
    for res in catalog::for_platform(&hw.os, &hw.arch) {
        let state = state_of(res, &r, installed, config);
        let _ = writeln!(
            out,
            "  {:<24} {:>8}  {:<28} {}",
            res.id,
            catalog::format_size(res.size()),
            state,
            res.title
        );
    }
    for m in &r.models {
        match (&m.device, &m.error) {
            (_, Some(e)) => {
                let _ = writeln!(out, "model '{}': {e}", m.model);
            }
            (Some(d), None) => {
                let _ = writeln!(out, "model '{}': will run on {d}", m.model);
            }
            _ => {}
        }
        if let Some(n) = &m.note {
            let _ = writeln!(out, "model '{}': {n}", m.model);
        }
    }
    // An installed version that cannot run its device (`Need::unusable`) counts as missing.
    let (updates, missing): (Vec<&resolve::Need>, Vec<&resolve::Need>) =
        r.needs.iter().partition(|n| resolve::is_plain_update(n));
    let size = |l: &[&resolve::Need]| catalog::format_size(l.iter().map(|n| n.size()).sum());
    let how = if config.auto_download {
        " or start the service (auto_download is on)"
    } else {
        ""
    };
    if r.needs.is_empty() {
        let _ = writeln!(out, "Everything the config needs is installed.");
    }
    if !missing.is_empty() {
        let _ = writeln!(
            out,
            "Missing {} ({}); run `{}`{how}.",
            missing.len(),
            size(&missing),
            resolve::FETCH_FOR_CONFIG,
        );
    }
    for n in &missing {
        if let (Some(old), Some(why)) = (&n.update_from, &n.unusable) {
            let _ = writeln!(
                out,
                "Needed: {} {} replaces the installed {old}, which cannot run here: {why} ({}).",
                n.resource.title, n.resource.version, n.reason
            );
        }
    }
    for n in &updates {
        let _ = writeln!(
            out,
            "Update: {} {} replaces the installed {} ({}).",
            n.resource.title,
            n.resource.version,
            n.update_from.as_deref().unwrap_or("?"),
            n.reason
        );
    }
    if !updates.is_empty() {
        let _ = writeln!(
            out,
            "{} update(s) ({}); the installed versions keep working until they are replaced, \
             and a loaded runtime uses its update once the service or the program is restarted; \
             run `{}`{how}.",
            updates.len(),
            size(&updates),
            resolve::FETCH_FOR_CONFIG,
        );
    }
    out
}

fn state_of(res: &Resource, r: &Resolution, installed: &Installed, config: &Config) -> String {
    // The Resources card's rule, so the two never disagree.
    let installed_now = super::status::is_installed(res, installed, config);
    if res.kind == ResourceKind::ExportModel && !installed_now {
        let users: Vec<&str> = r
            .models
            .iter()
            .filter(|m| m.needs_export == Some(res.id))
            .map(|m| m.model.as_str())
            .collect();
        return if users.is_empty() {
            "not exported (export)".to_string()
        } else {
            format!("needs export: {}", users.join(", "))
        };
    }
    if installed_now && res.kind == ResourceKind::ExportModel {
        return "exported".to_string();
    }
    if installed_now {
        let active = res.flavor().is_some() && res.flavor() == installed.active_ort;
        let update = installed
            .installed_version(res.id)
            .filter(|v| *v != res.version)
            .map(|old| {
                if installed.update_staged(res) {
                    format!("{old}, {} downloaded for the next start", res.version)
                } else {
                    format!("{old}, {} available", res.version)
                }
            });
        return match (update, active) {
            (Some(u), true) => format!("installed {u} (active)"),
            (Some(u), false) => format!("installed {u}"),
            (None, true) => "installed (active)".to_string(),
            (None, false) => "installed".to_string(),
        };
    }
    if let Some(n) = r.needs.iter().find(|n| n.id() == res.id) {
        return format!("needed: {}", n.blocking_models.join(", "));
    }
    if r.optional.iter().any(|n| n.id() == res.id) {
        return "optional (large, --allow-large)".to_string();
    }
    if super::status::own_model(res, &super::status::target_dir(config, res)).is_some() {
        return "your own file".to_string();
    }
    "available".to_string()
}

/// Largest response [`remote_size`] counts byte by byte when the server sends no size.
const COUNT_BODY_MAX: u64 = 64 * 1024 * 1024;

/// What a pinned URL said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Remote {
    /// The size it reports.
    Size(u64),
    /// A gated part refused the anonymous request, as it should: the repo and revision exist.
    /// CI holds no token, so the size is not checked.
    Gated,
}

/// Total size a server reports for `url`: `Content-Range: bytes 0-0/<total>` of a one-byte
/// range request, else `Content-Length` when the range is ignored, else (streamed responses such
/// as GitHub source archives) the length of the body, up to [`COUNT_BODY_MAX`]. For a `gated`
/// part, and only there, 401 with `X-Error-Code: GatedRepo` is [`Remote::Gated`]. Errors drop
/// reqwest's URL (`without_url`): after a redirect it is a signed CDN URL, and this output goes to a
/// public CI log.
async fn remote_size(client: &reqwest::Client, url: &str, gated: bool) -> Result<Remote> {
    let resp = client
        .get(url)
        .header(reqwest::header::RANGE, "bytes=0-0")
        .send()
        .await
        .map_err(reqwest::Error::without_url)?;
    if gated
        && resp.status() == reqwest::StatusCode::UNAUTHORIZED
        && super::hf_token::has_gated_header(resp.headers())
    {
        return Ok(Remote::Gated);
    }
    let mut resp = resp
        .error_for_status()
        .map_err(reqwest::Error::without_url)?;
    let total = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.rsplit('/').next())
        .and_then(|v| v.trim().parse::<u64>().ok());
    if let Some(n) = total.or(resp.content_length()) {
        return Ok(Remote::Size(n));
    }
    let mut n = 0u64;
    while let Some(chunk) = resp.chunk().await.map_err(reqwest::Error::without_url)? {
        n += chunk.len() as u64;
        if n > COUNT_BODY_MAX {
            bail!("no size in the response (and the body is over {COUNT_BODY_MAX} bytes)");
        }
    }
    Ok(Remote::Size(n))
}

/// Every pinned resource `--check-urls` checks: [`catalog::all`] plus the training pins that are
/// not part of it (the `train-base:*` weights, the public night subset `train-data:lila-night`,
/// the `autolabel:*` labeler checkpoints and the `import-data:*` footage).
pub fn url_check_resources() -> impl Iterator<Item = &'static Resource> {
    catalog::all()
        .chain(catalog::TRAIN_BASE_WEIGHTS)
        .chain(catalog::lila_night())
        .chain(catalog::AUTOLABEL_WEIGHTS)
        .chain(catalog::IMPORT_DATASETS)
}

/// URLs checked at once.
const CHECK_CONCURRENCY: usize = 16;

/// `list-resources --check-urls`: every distinct pinned URL ([`url_check_resources`], all
/// platforms) must answer with exactly the pinned size. Prints one line per URL (in URL order;
/// [`CHECK_CONCURRENCY`] requests in flight); an error lists the failures.
pub fn check_urls() -> Result<()> {
    use futures_util::StreamExt;
    let mut parts: Vec<(&'static str, u64, bool)> = url_check_resources()
        .flat_map(|r| {
            let gated = catalog::gated(r.id).is_some();
            r.parts.iter().map(move |p| (p.url, p.size, gated))
        })
        .collect();
    parts.sort();
    parts.dedup();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = reqwest::Client::builder()
        .user_agent(concat!("blue-onyx-prism/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(30))
        .timeout(std::time::Duration::from_secs(120))
        .build()?;
    let mut failures = Vec::new();
    rt.block_on(async {
        let client = &client;
        let mut results =
            futures_util::stream::iter(parts.iter().map(|&(url, size, gated)| async move {
                (url, size, remote_size(client, url, gated).await)
            }))
            .buffered(CHECK_CONCURRENCY);
        while let Some((url, size, got)) = results.next().await {
            match got {
                Ok(Remote::Size(n)) if n == size => println!("ok    {size:>11}  {url}"),
                Ok(Remote::Gated) => println!("ok    {size:>11}  {url} (gated: size not checked)"),
                Ok(Remote::Size(n)) => {
                    println!("FAIL  {size:>11}  {url} (server says {n} bytes)");
                    failures.push(format!("{url}: size {n}, pinned {size}"));
                }
                Err(e) => {
                    println!("FAIL  {size:>11}  {url} ({e:#})");
                    failures.push(format!("{url}: {e:#}"));
                }
            }
        }
    });
    println!("{} URLs checked, {} failed", parts.len(), failures.len());
    if !failures.is_empty() {
        bail!("catalog URLs failed: {}", failures.join("; "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only where OpenVINO would be fetched for the config, and only while the variable is why not.
    #[test]
    fn a_fetch_says_that_the_variable_keeps_openvino_out() {
        const VAR: &str = "OPENVINO_INSTALL_DIR";
        let outside = crate::test_dirs::TempDir::new("fetch-variable");
        if !crate::test_dirs::in_own_process_with(
            "resources::commands::tests::a_fetch_says_that_the_variable_keeps_openvino_out",
            &[(VAR, &outside)],
        ) {
            return;
        }
        let outside = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
        let root = crate::test_dirs::TempDir::new("fetch-root");
        let mut config = Config::default();
        let mut req = FetchRequest {
            for_config: true,
            resources: Vec::new(),
            all_for_platform: false,
            allow_large: false,
        };
        // Without OpenVINO in it: `folder_warnings` tells of that.
        assert_eq!(variable_note(&config, &root, &req), None);
        crate::test_dirs::put_openvino(&outside);
        let note = variable_note(&config, &root, &req).unwrap();
        let names = format!("{VAR} names {}, so", outside.display());
        assert!(note.starts_with(&names), "{note}");
        // `openvino_dir` is why ours is not fetched.
        crate::test_dirs::put_openvino(&outside.join("own"));
        config.openvino_dir = Some(outside.join("own"));
        assert_eq!(variable_note(&config, &root, &req), None);
        config.openvino_dir = None;
        (req.for_config, req.resources) = (false, vec!["model:IPcam-general".into()]);
        assert_eq!(variable_note(&config, &root, &req), None);
    }

    /// One canned answer per connection.
    fn answering(head: &'static str) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = Vec::new();
                let mut b = [0u8; 1];
                while !buf.ends_with(b"\r\n\r\n") {
                    if s.read(&mut b).map_or(true, |n| n == 0) {
                        break;
                    }
                    buf.push(b[0]);
                }
                let _ = write!(s, "HTTP/1.1 {head}\r\nConnection: close\r\n\r\n");
            }
        });
        url
    }

    fn ask(url: &str, gated: bool) -> Result<Remote> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(remote_size(&reqwest::Client::new(), url, gated))
    }

    /// The weekly check holds no token: for a gated part the expected refusal is fine, and only
    /// that one; every other part stays strict.
    #[test]
    fn a_gated_refusal_counts_for_gated_parts_only() {
        let refused = answering("401 Unauthorized\r\nX-Error-Code: GatedRepo\r\nContent-Length: 0");
        assert_eq!(ask(&refused, true).unwrap(), Remote::Gated);
        assert!(ask(&refused, false).is_err());

        // A plain 401 (no such repo, say) and a 403 are failures for a gated part too.
        let plain = answering("401 Unauthorized\r\nContent-Length: 0");
        assert!(ask(&plain, true).is_err());
        let forbidden = answering("403 Forbidden\r\nX-Error-Code: GatedRepo\r\nContent-Length: 0");
        assert!(ask(&forbidden, true).is_err());
        let other =
            answering("401 Unauthorized\r\nX-Error-Code: RepoNotFound\r\nContent-Length: 0");
        assert!(ask(&other, true).is_err());

        // A gated part that opens up is sized like any other.
        let open =
            answering("206 Partial Content\r\nContent-Range: bytes 0-0/1234\r\nContent-Length: 0");
        assert_eq!(ask(&open, true).unwrap(), Remote::Size(1234));
    }

    /// A config file that cannot be written does not hide the refused download (`download-models`).
    #[test]
    fn the_errors_of_two_steps_are_both_said() {
        let failed = |text: &'static str| Err(anyhow::anyhow!(text));
        let said = |a, b| both(a, b).unwrap_err().to_string();
        assert_eq!(
            said(failed("refused"), failed("no config")),
            "refused; no config"
        );
        assert_eq!(said(failed("refused"), Ok(())), "refused");
        assert_eq!(said(Ok(()), failed("no config")), "no config");
        assert!(both(Ok(()), Ok(())).is_ok());
    }

    #[test]
    fn the_check_covers_the_gated_pins() {
        for g in catalog::GATED {
            assert!(url_check_resources().any(|r| r.id == g.id), "{}", g.id);
        }
    }
}
