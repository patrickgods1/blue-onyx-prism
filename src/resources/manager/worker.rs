//! The download worker: `worker_loop` (queue, backoff, bounded retries, panic containment), the
//! HTTPS-only client, `run_job` (download, verify, extract, swap into place) and the SHA-256
//! helpers (the cleanup of what interrupted installs leave is `super::leftovers`). Nothing
//! downloaded is executed here.

use super::*;

/// Now, in whole seconds since the Unix epoch (0 before it).
pub(crate) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub(super) fn worker_loop(shared: &Shared, rx: &Receiver<Msg>) {
    let _exit = WorkerExit(shared);
    // What interrupted installs left, before the first job (on this thread: a caller that starts
    // the manager under a lock does not wait for it). Skipped while another process downloads.
    super::leftovers::clean(
        &shared.opts.root,
        &[],
        SystemTime::now(),
        &mut Vec::new(),
        &|| shared.stop.load(Ordering::Relaxed),
    );
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            *shared.dead_reason.lock_recover() = Some(format!("creating its async runtime: {e}"));
            return;
        }
    };
    let client = match http_client() {
        Ok(c) => c,
        Err(e) => {
            *shared.dead_reason.lock_recover() = Some(format!("{e:#}"));
            return;
        }
    };
    let mut queue: VecDeque<(Job, u32)> = VecDeque::new();
    // (due, job, attempts so far)
    let mut retries: Vec<(Instant, Job, u32)> = Vec::new();
    loop {
        // Collect messages; block only when nothing is runnable.
        let msg = if queue.is_empty() {
            let next_due = retries.iter().map(|(d, _, _)| *d).min();
            match next_due {
                Some(d) => rx
                    .recv_timeout(d.saturating_duration_since(Instant::now()))
                    .ok(),
                None => rx.recv().ok().or(Some(Msg::Stop)),
            }
        } else {
            rx.try_recv().ok()
        };
        match msg {
            Some(Msg::Stop) => return,
            Some(Msg::Job(job)) => {
                let key = job.key();
                retries.retain(|(_, j, _)| j.key() != key);
                if !queue.iter().any(|(j, _)| j.key() == key) {
                    queue.push_back((*job, 0));
                }
                continue;
            }
            None => {}
        }
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        let now = Instant::now();
        let (due, later): (Vec<_>, Vec<_>) = retries.drain(..).partition(|(d, _, _)| *d <= now);
        retries = later;
        for (_, job, attempts) in due {
            // A retry cancelled while it waited stays cancelled.
            if shared.is_cancelled(&job.key()) {
                continue;
            }
            shared.set(&job, State::Queued);
            queue.push_back((job, attempts));
        }
        let Some((job, attempts)) = queue.pop_front() else {
            continue;
        };
        #[cfg(test)]
        if job.resource.id == TEST_PANIC_ID {
            panic!("test: download worker panics");
        }
        let key = job.key();
        {
            let mut cancels = shared.cancels.lock_recover();
            if cancels.keys.contains(&key) {
                // Cancelled while queued: its status says so already.
                continue;
            }
            cancels.running = Some(key.clone());
            shared.abort.store(false, Ordering::SeqCst);
            if shared.stop.load(Ordering::SeqCst) {
                shared.abort.store(true, Ordering::SeqCst);
            }
        }
        let result = run_job(shared, &client, &rt, &job);
        let cancelled = {
            let mut cancels = shared.cancels.lock_recover();
            cancels.running = None;
            cancels.keys.contains(&key)
        };
        if cancelled && result.is_err() && !shared.stop.load(Ordering::Relaxed) {
            tracing::info!("download of {} stopped: cancelled", job.resource.id);
            shared.set(
                &job,
                State::Failed {
                    error: CANCELLED.to_string(),
                    retry_at: None,
                    attempts,
                },
            );
            shared.emit(Event::Failed {
                key,
                id: job.resource.id,
                error: CANCELLED.to_string(),
                retry_at: None,
            });
            continue;
        }
        match result {
            Ok(()) => {
                shared.set(&job, State::Installed);
                shared.emit(Event::Installed {
                    key: job.key(),
                    id: job.resource.id,
                    target: job.target.clone(),
                });
            }
            Err(e) => {
                if shared.stop.load(Ordering::Relaxed) {
                    return;
                }
                let attempts = attempts + 1;
                crate::metrics::DOWNLOADS
                    .failures
                    .fetch_add(1, Ordering::Relaxed);
                let mut error = format!("{e:#}");
                let retryable = retryable(&e);
                let exhausted = shared.opts.max_attempts.is_some_and(|max| attempts >= max);
                let retry = shared.opts.retry && retryable && !exhausted;
                if shared.opts.retry && retryable && exhausted {
                    error = format!(
                        "{error} (gave up after {attempts} attempts; check the network \
                         connection, proxy and firewall, then {})",
                        retry_advice(job.resource)
                    );
                }
                let delay = (shared.opts.backoff)(attempts);
                let retry_at = retry.then(|| SystemTime::now() + delay);
                tracing::warn!(
                    "download of {} failed (attempt {attempts}): {error}{}",
                    job.resource.id,
                    if retry {
                        format!("; retrying in {} s", delay.as_secs())
                    } else {
                        String::new()
                    }
                );
                shared.set(
                    &job,
                    State::Failed {
                        error: error.clone(),
                        retry_at: retry_at.map(|t| {
                            t.duration_since(SystemTime::UNIX_EPOCH)
                                .map_or(0, |d| d.as_secs())
                        }),
                        attempts,
                    },
                );
                shared.emit(Event::Failed {
                    key: job.key(),
                    id: job.resource.id,
                    error,
                    retry_at,
                });
                if retry {
                    retries.push((Instant::now() + delay, job, attempts));
                }
            }
        }
    }
}

/// How to start a download again by hand. Only what [`crate::resources::catalog::find`] resolves
/// has a Download button and a `fetch` command; the training pins (`autolabel:*`, `train-base:*`)
/// come back with the job that needs them.
fn retry_advice(res: &Resource) -> String {
    let here = crate::resources::catalog::Platform::current();
    match crate::resources::catalog::find(res.id, here.os, here.arch) {
        Some(_) => format!(
            "press Download on the Config page or run `{}`",
            fetch_command(res)
        ),
        None => "start again what asked for this download".to_string(),
    }
}

/// Resource id whose job panics the worker (tests of RS-04 only).
#[cfg(test)]
const TEST_PANIC_ID: &str = "model:test-worker-panic";

/// `http://` to the loopback address is accepted only in the crate's own test build (the
/// fixture server of the unit tests) or after [`allow_loopback_http_for_tests`]; otherwise the
/// client is HTTPS-only.
static LOOPBACK_HTTP_ALLOWED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(cfg!(test));

fn loopback_http_allowed() -> bool {
    LOOPBACK_HTTP_ALLOWED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Accept plain `http://127.0.0.1:*` / `http://localhost:*` download URLs for the rest of the
/// process. Only for integration tests with a loopback fixture server; no config or CLI path
/// reaches it. Must be called before the first download.
pub fn allow_loopback_http_for_tests() {
    LOOPBACK_HTTP_ALLOWED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The download client: HTTPS only (plus loopback `http://` under `cfg(test)`), the same
/// rule applied to every redirect target, at most [`MAX_REDIRECTS`] hops.
pub(crate) fn http_client() -> Result<reqwest::Client> {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        // `previous` holds the initial URL and every hop so far.
        if attempt.previous().len() > MAX_REDIRECTS {
            return attempt.error(RedirectRefused::TooMany);
        }
        let next = attempt.url().to_string();
        if url_allowed(&next) {
            attempt.follow()
        } else {
            attempt.error(RedirectRefused::Scheme(without_query(&next).to_string()))
        }
    });
    reqwest::Client::builder()
        .user_agent(concat!("blue-onyx-prism/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .https_only(!loopback_http_allowed())
        .redirect(policy)
        .build()
        .context("creating HTTP client")
}

/// Why a redirect was not followed (wrapped in a `reqwest::Error` that `is_redirect()`).
#[derive(Debug, thiserror::Error)]
enum RedirectRefused {
    #[error(
        "redirect to {0} refused: only https URLs are allowed (a changed server or an \
         intercepting proxy); update Blue Onyx Prism or report it"
    )]
    Scheme(String),
    #[error("too many redirects (more than {MAX_REDIRECTS})")]
    TooMany,
}

/// `url` for an error message: a signed URL's query is a credential.
fn without_query(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or(url)
}

/// `https://`, or `http://` to the loopback address when [`loopback_http_allowed`].
fn url_allowed(url: &str) -> bool {
    url.starts_with("https://")
        || (loopback_http_allowed()
            && (url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:")))
}

fn check_url(url: &str) -> Result<()> {
    if url_allowed(url) {
        Ok(())
    } else {
        Err(anyhow!(UrlRefused(url.to_string())))
    }
}

/// What a gated resource adds to a download: its entry and the token of this attempt.
struct Gate<'a> {
    gated: &'static Gated,
    host: &'a str,
    token: Option<HfToken>,
}

/// The [`Gate`] of `res`; None for an ordinary resource, which never sees a token.
fn gate_of<'a>(shared: &'a Shared, res: &Resource) -> Option<Gate<'a>> {
    crate::resources::catalog::gated(res.id).map(|gated| Gate {
        gated,
        host: &shared.opts.hf.host,
        token: (shared.opts.hf.token)(),
    })
}

/// What every step of one job reads: the worker's state, its HTTP client and runtime, the job.
struct JobRun<'a> {
    shared: &'a Shared,
    client: &'a reqwest::Client,
    rt: &'a tokio::runtime::Runtime,
    job: &'a Job,
}

/// Install one job (steps 1-6 of the module docs).
fn run_job(
    shared: &Shared,
    client: &reqwest::Client,
    rt: &tokio::runtime::Runtime,
    job: &Job,
) -> Result<()> {
    let res = job.resource;
    let local = job.local_archives.is_some();
    // Installed, or downloaded already and waiting for the next start (`in_use::place`).
    // A staged update counts only beside the install it replaces: with that install gone (deleted
    // by hand), nothing would ever swap it in (RA resources-11).
    let already_done = || {
        is_installed(res, &job.target)
            || (read_manifest(&job.target.join(MANIFEST_FILE)).is_some_and(|m| m.id == res.id)
                && super::in_use::staged_version(res.id, &job.target).as_deref()
                    == Some(job.version()))
    };
    if !local && already_done() {
        return Ok(());
    }
    let _lock = DownloadLock::acquire(&shared.opts.root, shared.opts.lock_wait, &shared.abort)?;
    if !local && already_done() {
        return Ok(());
    }
    if !local && let Some(damage) = install_damage(&manifest_path(res, &job.target), &job.target) {
        tracing::warn!(
            "{}: {damage} in {}, although its manifest lists it; antivirus or a manual delete \
             is the usual cause. Installing it again; if it comes back, exclude that folder from \
             the scanner",
            res.id,
            job.target.display()
        );
    }
    let total = res.size();
    let mut last_report = Instant::now() - Duration::from_secs(1);
    let mut progress = |bytes: u64, force: bool| {
        if force || last_report.elapsed() >= Duration::from_millis(100) {
            last_report = Instant::now();
            shared.set(job, State::Downloading { bytes, total });
        }
    };
    let run = JobRun {
        shared,
        client,
        rt,
        job,
    };
    if res.parts.iter().all(|p| p.layout == Layout::File) {
        install_files(&run, &mut progress)
    } else {
        install_archives(&run, &mut progress)
    }
}

/// Download `part` to `partial` (resuming what is there), verify it, rename it to `dest`.
/// `progress` hears `base` plus the bytes of this part so far.
fn fetch_part(
    run: &JobRun<'_>,
    part: &crate::resources::catalog::Part,
    partial: &Path,
    dest: &Path,
    base: u64,
    progress: &mut dyn FnMut(u64, bool),
) -> Result<()> {
    let gate = gate_of(run.shared, run.job.resource);
    run.rt.block_on(download_part(
        run.client,
        part,
        partial,
        &run.shared.abort,
        gate.as_ref(),
        |b| progress(base + b, false),
    ))?;
    run.shared.set(run.job, State::Verifying);
    verify(partial, part, &run.shared.abort)?;
    std::fs::rename(partial, dest).with_context(|| format!("renaming to {}", dest.display()))
}

/// Model files: verified, then renamed into place next to the target; then the manifest.
fn install_files(run: &JobRun<'_>, progress: &mut dyn FnMut(u64, bool)) -> Result<()> {
    let (shared, job) = (run.shared, run.job);
    let res = job.resource;
    std::fs::create_dir_all(&job.target)
        .with_context(|| format!("creating {}", job.target.display()))?;
    let mut done = 0u64;
    let mut files = Vec::new();
    for part in res.parts {
        let dest = job.target.join(part.file_name);
        // A file of the right size is about to be hashed: gigabytes, so it shows.
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == part.size) {
            shared.set(job, State::Verifying);
        }
        if file_matches(&dest, part.size, part.sha256, &shared.abort)? {
            done += part.size;
        } else {
            let partial = job.target.join(format!("{}.partial", part.file_name));
            fetch_part(run, part, &partial, &dest, done, progress)?;
            done += part.size;
            progress(done, true);
        }
        files.push(part.file_name.to_string());
    }
    write_manifest(
        &manifest_path(res, &job.target),
        &Manifest {
            id: res.id.to_string(),
            version: job.version().to_string(),
            sha256: res.parts.iter().map(|p| p.sha256.to_string()).collect(),
            files,
        },
        &job.target,
    )
}

/// Archives: download (or take local ones), extract into staging, swap into place.
fn install_archives(run: &JobRun<'_>, progress: &mut dyn FnMut(u64, bool)) -> Result<()> {
    let (shared, job) = (run.shared, run.job);
    let res = job.resource;
    let local = job.local_archives.is_some();
    let downloads = shared.opts.root.join(DOWNLOADS_DIR);
    let mut archives: Vec<PathBuf> = Vec::new();
    match &job.local_archives {
        Some(local) => {
            if local.len() != res.parts.len() {
                bail!(
                    "{} needs {} archive(s), got {}",
                    res.id,
                    res.parts.len(),
                    local.len()
                );
            }
            archives.extend(local.iter().cloned());
        }
        None => {
            std::fs::create_dir_all(&downloads)
                .with_context(|| format!("creating {}", downloads.display()))?;
            let mut done = 0u64;
            for part in res.parts {
                let file = downloads.join(part.file_name);
                if !file_matches(&file, part.size, part.sha256, &shared.abort)? {
                    let partial = downloads.join(format!("{}.partial", part.file_name));
                    fetch_part(run, part, &partial, &file, done, progress)?;
                }
                done += part.size;
                progress(done, true);
                archives.push(file);
            }
        }
    }

    shared.set(job, State::Extracting);
    let platform = res
        .platform
        .unwrap_or_else(crate::resources::catalog::Platform::current);
    let target = Target {
        os: platform.os,
        arch: platform.arch,
    };
    let staging = sibling(&job.target, "staging")?;
    remove_any(&staging)?;
    let result = (|| -> Result<BTreeSet<String>> {
        let mut got = BTreeSet::new();
        for (part, archive) in res.parts.iter().zip(&archives) {
            let kind = match &job.local_archives {
                Some(_) => archive_kind_of(archive).or(part.archive),
                None => part.archive,
            }
            .with_context(|| format!("{} is not an archive", archive.display()))?;
            if shared.abort.load(Ordering::Relaxed) {
                bail!("cancelled before extracting {}", archive.display());
            }
            got.extend(extract::extract_part_until(
                archive,
                kind,
                part.layout,
                res.flavor(),
                target,
                &staging,
                &shared.abort,
            )?);
        }
        extract::finalize(res, job.version(), target, &staging, &mut got)?;
        let manifest = Manifest {
            id: res.id.to_string(),
            version: job.version().to_string(),
            sha256: if local {
                Vec::new()
            } else {
                res.parts.iter().map(|p| p.sha256.to_string()).collect()
            },
            files: got.iter().cloned().collect(),
        };
        write_manifest(&staging.join(MANIFEST_FILE), &manifest, &staging)?;
        Ok(got)
    })();
    if let Err(e) = result {
        let _ = remove_any(&staging);
        return Err(e);
    }
    super::in_use::place(res, &staging, &job.target)?;
    if !local {
        for a in &archives {
            let keep = super::leftovers::keep_marker(a);
            if job.keep_downloads {
                // Kept on purpose: the cleanup leaves an archive with this marker alone.
                if let Err(e) = super::leftovers::write_keep_marker(&keep) {
                    tracing::debug!("{}: {e}", keep.display());
                }
            } else {
                let _ = std::fs::remove_file(a);
                let _ = std::fs::remove_file(keep);
            }
        }
    }
    if job.activate_ort
        && let (Some(flavor), Some(parent)) = (res.flavor(), job.target.parent())
    {
        crate::backend::libs::write_active_flavor(parent, flavor.as_str())
            .with_context(|| format!("marking {flavor} active in {}", parent.display()))?;
    }
    Ok(())
}

fn archive_kind_of(p: &Path) -> Option<ArchiveKind> {
    let n = p.to_string_lossy().to_ascii_lowercase();
    if n.ends_with(".zip") || n.ends_with(".nupkg") || n.ends_with(".whl") {
        Some(ArchiveKind::Zip)
    } else if n.ends_with(".tgz") || n.ends_with(".tar.gz") {
        Some(ArchiveKind::TarGz)
    } else {
        None
    }
}

/// `<parent>/.<name>.<what>` next to `dir` (same filesystem, so renames are atomic).
fn sibling(dir: &Path, what: &str) -> Result<PathBuf> {
    let name = dir
        .file_name()
        .with_context(|| format!("{} has no directory name", dir.display()))?
        .to_string_lossy();
    let parent = dir.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    Ok(parent.join(format!(".{name}.{what}")))
}

/// Bytes of the regular files under `p`, recursively (symlinks not followed); 0 when it cannot
/// be read. For the size `setup-*` reports.
pub(crate) fn dir_size(p: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(p) else {
        return 0;
    };
    rd.filter_map(|e| e.ok())
        .map(|e| match e.file_type() {
            Ok(t) if t.is_dir() => dir_size(&e.path()),
            Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
            _ => 0,
        })
        .sum()
}

/// Remove `p` whether it is a file, a directory tree or a symlink; absent is fine.
pub(crate) fn remove_any(p: &Path) -> Result<()> {
    match std::fs::symlink_metadata(p) {
        Ok(m) if m.is_dir() => {
            std::fs::remove_dir_all(p).with_context(|| format!("removing {}", p.display()))
        }
        Ok(_) => std::fs::remove_file(p).with_context(|| format!("removing {}", p.display())),
        Err(_) => Ok(()),
    }
}

/// Move a finished `staging` directory to `target` (a runtime another process may have loaded goes
/// through [`super::in_use::place`] first):
/// - `target` absent: one rename.
/// - `target` is a previous install of the same resource and nothing else
///   ([`super::exclusively_ours`]): rename it aside, rename staging in, delete the old one
///   (restored if the second rename fails).
/// - otherwise (a directory we do not own exclusively, e.g. a legacy flat `onnxruntime/` that
///   also holds per-flavor installs, a user `--dir` / `--dest`, or an install merged into one
///   earlier): merge file by file, first removing ONNX Runtime files of a previous install so
///   flavors never mix. The manifest it brings says so ([`super::mark_merged`]), so the directory
///   is never replaced as a whole later, even when its other files are gone (QA-025).
pub(super) fn put_in_place(res: &Resource, staging: &Path, target: &Path) -> Result<()> {
    let ort_windows = match res.kind {
        ResourceKind::OnnxRuntime(_) => Some(res.platform.is_some_and(|p| p.os == "windows")),
        _ => None,
    };
    put_files(res.id, ort_windows, staging, target)
}

/// [`put_in_place`] for resource `id`; `ort_windows` is Some for an ONNX Runtime install (whether
/// its file names are Windows ones).
pub(super) fn put_files(
    id: &str,
    ort_windows: Option<bool>,
    staging: &Path,
    target: &Path,
) -> Result<()> {
    let in_use_hint = |e: std::io::Error| {
        anyhow!(e).context(format!(
            "replacing {} (if a running process has its libraries loaded, stop it or restart \
             to finish the update)",
            target.display()
        ))
    };
    if std::fs::symlink_metadata(target).is_err() {
        return std::fs::rename(staging, target).map_err(in_use_hint);
    }
    if super::exclusively_ours(target, id) {
        return swap_owned(staging, target);
    }
    if let Some(windows) = ort_windows
        && let Ok(rd) = std::fs::read_dir(target)
    {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let is_file = e.file_type().is_ok_and(|t| t.is_file() || t.is_symlink());
            if is_file && extract::is_ort_file(&name, windows) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    super::mark_merged(staging)?;
    merge_dir(staging, target)?;
    remove_any(staging)
}

/// Replace the install `target` (ours, see [`put_in_place`]) by the complete directory `from`:
/// rename `target` aside, rename `from` in, delete the old one (restored if the second rename
/// fails).
fn swap_owned(from: &Path, target: &Path) -> Result<()> {
    let in_use_hint = |e: std::io::Error| {
        anyhow!(e).context(format!(
            "replacing {} (if a running process has its libraries loaded, stop it or restart \
             to finish the update)",
            target.display()
        ))
    };
    let old = sibling(target, &format!("old-{}", std::process::id()))?;
    remove_any(&old)?;
    std::fs::rename(target, &old).map_err(in_use_hint)?;
    if let Err(e) = std::fs::rename(from, target) {
        let _ = std::fs::rename(&old, target);
        return Err(in_use_hint(e));
    }
    if let Err(e) = remove_any(&old) {
        tracing::warn!(
            "could not remove the previous install {}: {e:#}",
            old.display()
        );
    }
    Ok(())
}

fn merge_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    for e in std::fs::read_dir(from).with_context(|| format!("reading {}", from.display()))? {
        let e = e?;
        let src = e.path();
        let dst = to.join(e.file_name());
        let ty = e.file_type()?;
        if ty.is_dir() {
            merge_dir(&src, &dst)?;
        } else {
            if std::fs::symlink_metadata(&dst).is_ok() {
                remove_any(&dst)?;
            }
            std::fs::rename(&src, &dst).with_context(|| format!("moving {}", dst.display()))?;
        }
    }
    Ok(())
}

/// Lowercase hex SHA-256 of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Lowercase hex SHA-256 of a file.
pub fn sha256_file(path: &Path) -> Result<String> {
    sha256_file_until(path, &AtomicBool::new(false))
}

/// [`sha256_file`], giving up with "cancelled" as soon as `stop` is set (checked per MiB).
pub(crate) fn sha256_file_until(path: &Path, stop: &AtomicBool) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        if stop.load(Ordering::Relaxed) {
            bail!("cancelled while hashing {}", path.display());
        }
        let n = f
            .read(&mut buf)
            .with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(
            buf.get(..n)
                .context("read returned more bytes than the buffer holds")?,
        );
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// `path` exists with exactly `size` bytes and the pinned hash.
fn file_matches(path: &Path, size: u64, sha256: &str, stop: &AtomicBool) -> Result<bool> {
    match std::fs::metadata(path) {
        Ok(m) if m.is_file() && m.len() == size => Ok(sha256_file_until(path, stop)? == sha256),
        _ => Ok(false),
    }
}

/// Check size and hash of a finished download; delete it on mismatch.
fn verify(path: &Path, part: &crate::resources::catalog::Part, stop: &AtomicBool) -> Result<()> {
    let len = std::fs::metadata(path)
        .with_context(|| format!("reading {}", path.display()))?
        .len();
    if len != part.size {
        let _ = std::fs::remove_file(path);
        bail!(
            "size mismatch for {}: expected {} bytes, got {len}; the file was deleted",
            part.file_name,
            part.size
        );
    }
    let actual = sha256_file_until(path, stop)?;
    if actual != part.sha256 {
        let _ = std::fs::remove_file(path);
        return Err(anyhow!(HashMismatch {
            file: part.file_name.to_string(),
            expected: part.sha256.to_string(),
            actual,
        }));
    }
    Ok(())
}

/// Total size from a `Content-Range: bytes a-b/total` header, when stated.
fn content_range(resp: &reqwest::Response) -> Option<(u64, u64)> {
    let v = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)?
        .to_str()
        .ok()?;
    let v = v.strip_prefix("bytes ")?;
    let (range, total) = v.split_once('/')?;
    let start = range.split('-').next()?.parse::<u64>().ok()?;
    let total = total.parse::<u64>().ok()?;
    Some((start, total))
}

fn size_mismatch(
    part: &crate::resources::catalog::Part,
    offered: impl std::fmt::Display,
) -> anyhow::Error {
    anyhow!(SizeMismatch {
        file: part.file_name.to_string(),
        expected: part.size,
        offered: offered.to_string(),
    })
}

/// Open `partial` to write to, and the bytes it holds: at its end with `append`, else a new file
/// in its place. Never through a link ([`crate::private_dir::nofollow`]).
fn open_partial(partial: &Path, append: bool) -> std::io::Result<(std::fs::File, u64)> {
    use crate::private_dir::nofollow;
    use std::io::{Seek, SeekFrom};
    if !append {
        return nofollow::create_new(partial).map(|f| (f, 0));
    }
    let mut f = nofollow::open_or_create(partial)?;
    let have = f.seek(SeekFrom::End(0))?;
    Ok((f, have))
}

/// The bytes of an unfinished download at `partial` to go on from. One that cannot be gone on with
/// (a link, a file with a second name seen by root) counts as none: it is replaced.
fn resumable(partial: &Path) -> u64 {
    match crate::private_dir::nofollow::open_read(partial).and_then(|f| f.metadata()) {
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

/// Stream `part` into `partial`, resuming from its current length with a `Range` request.
/// `progress` gets the bytes of this part on disk.
///
/// The response is checked against the pinned size before and while streaming: a
/// `Content-Length` (or `Content-Range` total) that disagrees with it, or a body that keeps
/// coming past it, is a permanent [`SizeMismatch`] (the `.partial` is deleted). A body that
/// stops short is an interrupted transfer, resumed on the next attempt; the whole file is
/// hashed by [`verify`] afterwards, resumed or not.
///
/// With a `gate` the first request carries the token (when it goes to the gate's host), and a
/// refusal is a permanent [`GatedRefused`]. reqwest's errors name the URL they failed on, here
/// possibly a signed one, so each is stripped of it and names the pinned URL.
async fn download_part(
    client: &reqwest::Client,
    part: &crate::resources::catalog::Part,
    partial: &Path,
    stop: &AtomicBool,
    gate: Option<&Gate<'_>>,
    mut progress: impl FnMut(u64),
) -> Result<()> {
    use futures_util::StreamExt;
    check_url(part.url)?;
    let mut have = resumable(partial);
    if have > part.size {
        std::fs::remove_file(partial).ok();
        have = 0;
    }
    if have == part.size {
        return Ok(());
    }
    let mut req = client.get(part.url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    if let Some(g) = gate {
        req = hf_token::signed(req, part.url, g.token.as_ref(), g.host);
    }
    let resp = req
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("GET {}", part.url))?;
    if !url_allowed(resp.url().as_str()) {
        bail!(UrlRefused(without_query(resp.url().as_str()).to_string()));
    }
    let status = resp.status();
    if let Some(g) = gate
        && let Some(refusal) = hf_token::refusal(
            status.as_u16(),
            hf_token::has_gated_header(resp.headers()),
            hf_token::url_on_host(resp.url().as_str(), g.host),
        )
    {
        return Err(anyhow!(GatedRefused {
            file: part.file_name.to_string(),
            refusal,
            gated: g.gated,
            token: g.token.as_ref().map(HfToken::source),
        }));
    }
    let append = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        // Only append when the server resumed exactly where we are, in a file of the
        // pinned size.
        let (start, total) = content_range(&resp)
            .with_context(|| format!("GET {}: 206 without a usable Content-Range", part.url))?;
        if total != part.size {
            std::fs::remove_file(partial).ok();
            return Err(size_mismatch(part, total));
        }
        if start != have {
            bail!(
                "GET {}: server resumed at {start}, expected {have}",
                part.url
            );
        }
        true
    } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        std::fs::remove_file(partial).ok();
        bail!("GET {}: range not satisfiable; restarting", part.url);
    } else {
        resp.error_for_status_ref()
            .map_err(|e| e.without_url())
            .with_context(|| format!("GET {}", part.url))?;
        false
    };
    if !append {
        have = 0;
    }
    // The announced body must be exactly what is still missing (when it is announced at all:
    // chunked responses have no Content-Length and are checked by the running count).
    if let Some(len) = resp.content_length()
        && len != part.size - have
    {
        std::fs::remove_file(partial).ok();
        return Err(size_mismatch(part, have + len));
    }
    if let Some(parent) = partial.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let (mut f, at) =
        open_partial(partial, append).with_context(|| format!("opening {}", partial.display()))?;
    if at != have {
        bail!(
            "{} changed while its download was starting; trying again",
            partial.display()
        );
    }
    progress(have);
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if stop.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let chunk = chunk
            .map_err(reqwest::Error::without_url)
            .with_context(|| format!("downloading {}", part.url))?;
        have = have.saturating_add(chunk.len() as u64);
        if have > part.size {
            drop(f);
            std::fs::remove_file(partial).ok();
            return Err(size_mismatch(part, format!(">{}", part.size)));
        }
        f.write_all(&chunk)
            .with_context(|| format!("writing {}", partial.display()))?;
        crate::metrics::DOWNLOADS
            .bytes
            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        progress(have);
    }
    f.flush()?;
    if have != part.size {
        bail!(
            "download of {} interrupted at {have} of {} bytes (will resume)",
            part.url,
            part.size
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelFamilyKind;
    use crate::resources::catalog::{Part, Platform, Provides};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn backoff_schedule() {
        let s: Vec<u64> = (1..=7).map(|a| backoff(a).as_secs()).collect();
        assert_eq!(s, [30, 60, 120, 240, 300, 300, 300]);
        assert_eq!(backoff(0).as_secs(), 30);
        assert_eq!(backoff(u32::MAX), BACKOFF_MAX);
    }

    /// A scratch folder `bop-mgr-<tag>-<uuid>`, removed on drop (also when the test fails).
    fn tmp(tag: &str) -> crate::test_dirs::TempDir {
        crate::test_dirs::TempDir::new(&format!("mgr-{tag}"))
    }

    fn leak(s: String) -> &'static str {
        Box::leak(s.into_boxed_str())
    }

    fn sha_hex(data: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    /// How the fixture server misbehaves.
    #[derive(Default, Clone)]
    struct Mode {
        /// Cut the first full response off after half the body (to exercise resume).
        cut_first: bool,
        /// Answer the first request with a 302 to this location.
        redirect_first: Option<String>,
        /// Serve a ranged request from this body instead (a file that changed upstream).
        ranged_body: Option<Vec<u8>>,
        /// Send this many extra bytes after the body, announced in `Content-Length`.
        extra_announced: usize,
        /// Send this many extra bytes after the body, not announced.
        extra_silent: usize,
        /// No `Content-Length` at all (body until the connection closes), so only the running
        /// byte count can catch an oversize body.
        no_length: bool,
        /// Answer every request with this status line and headers, no body.
        refuse: Option<&'static str>,
        /// Answer every request with a 302 to this location.
        redirect_always: Option<String>,
        /// Send the body in 4 KiB pieces with this pause between them (a slow link).
        drip: Option<Duration>,
    }

    /// Minimal HTTP/1.1 file server: honors `Range: bytes=N-`, misbehaves per [`Mode`].
    /// Counts requests and ranged requests.
    struct Server {
        url: String,
        requests: Arc<AtomicUsize>,
        ranged: Arc<AtomicUsize>,
        /// The head of every request, as sent.
        heads: Arc<Mutex<Vec<String>>>,
    }

    fn serve(body: Vec<u8>, cut_first: bool) -> Server {
        serve_with(
            body,
            Mode {
                cut_first,
                ..Mode::default()
            },
        )
    }

    fn serve_with(body: Vec<u8>, mode: Mode) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let ranged = Arc::new(AtomicUsize::new(0));
        let heads = Arc::new(Mutex::new(Vec::new()));
        let (rq, rg, hd) = (
            Arc::clone(&requests),
            Arc::clone(&ranged),
            Arc::clone(&heads),
        );
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { continue };
                let mut buf = Vec::new();
                let mut byte = [0u8; 1];
                while !buf.ends_with(b"\r\n\r\n") {
                    if s.read(&mut byte).map_or(true, |n| n == 0) {
                        break;
                    }
                    buf.push(byte[0]);
                }
                hd.lock_recover()
                    .push(String::from_utf8_lossy(&buf).into_owned());
                let head = String::from_utf8_lossy(&buf).to_ascii_lowercase();
                let n = rq.fetch_add(1, Ordering::SeqCst);
                if let Some(line) = mode.refuse {
                    let _ = write!(
                        s,
                        "HTTP/1.1 {line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = s.flush();
                    continue;
                }
                if let Some(loc) = &mode.redirect_always {
                    let _ = write!(
                        s,
                        "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = s.flush();
                    continue;
                }
                if n == 0
                    && let Some(loc) = &mode.redirect_first
                {
                    let _ = write!(
                        s,
                        "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = s.flush();
                    continue;
                }
                let start = head
                    .lines()
                    .find_map(|l| l.strip_prefix("range: bytes="))
                    .and_then(|r| r.trim().trim_end_matches('-').parse::<usize>().ok());
                let (status, slice, extra) = match start {
                    Some(st) => {
                        rg.fetch_add(1, Ordering::SeqCst);
                        let src = mode.ranged_body.as_deref().unwrap_or(&body);
                        (
                            "206 Partial Content",
                            &src[st.min(src.len())..],
                            format!(
                                "Content-Range: bytes {st}-{}/{}\r\n",
                                src.len().saturating_sub(1),
                                src.len()
                            ),
                        )
                    }
                    None => ("200 OK", &body[..], String::new()),
                };
                let length = if mode.no_length {
                    String::new()
                } else {
                    format!("Content-Length: {}\r\n", slice.len() + mode.extra_announced)
                };
                let _ = write!(
                    s,
                    "HTTP/1.1 {status}\r\n{length}{extra}Connection: close\r\n\r\n"
                );
                let send = if mode.cut_first && n == 0 {
                    &slice[..slice.len() / 2]
                } else {
                    slice
                };
                match mode.drip {
                    Some(pause) => {
                        for piece in send.chunks(4096) {
                            if s.write_all(piece).and_then(|()| s.flush()).is_err() {
                                break;
                            }
                            std::thread::sleep(pause);
                        }
                    }
                    None => {
                        let _ = s.write_all(send);
                    }
                }
                let pad = vec![0u8; mode.extra_announced + mode.extra_silent];
                let _ = s.write_all(&pad);
                let _ = s.flush();
            }
        });
        Server {
            url,
            requests,
            ranged,
            heads,
        }
    }

    fn model_resource(url: &str, data: &[u8], sha: Option<String>) -> &'static Resource {
        let part = Part {
            url: leak(url.to_string()),
            sha256: leak(sha.unwrap_or_else(|| sha_hex(data))),
            size: data.len() as u64,
            file_name: "test-model.onnx",
            archive: None,
            layout: Layout::File,
        };
        Box::leak(Box::new(Resource {
            id: "model:test-model",
            kind: ResourceKind::Model,
            version: "1",
            platform: None,
            parts: Box::leak(vec![part].into_boxed_slice()),
            dest: "models",
            provides: Provides::Model {
                name: "test-model",
                family: ModelFamilyKind::Yolo5,
            },
            title: "Model test-model",
            description: "test",
            license: "MIT",
        }))
    }

    fn body() -> Vec<u8> {
        (0..300_000u32).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn download_resumes_after_an_interrupted_transfer() {
        let data = body();
        let server = serve(data.clone(), true);
        let res = model_resource(&server.url, &data, None);
        let root = tmp("resume");
        let opts = ManagerOptions {
            backoff: |_| Duration::from_millis(10),
            retry: true,
            ..ManagerOptions::new(root.to_path_buf())
        };
        let m = Manager::start(opts);
        let events = m.subscribe();
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        // First attempt fails half way (retry scheduled), the second resumes with Range.
        let first = events.recv_timeout(Duration::from_secs(20)).unwrap();
        assert!(
            matches!(
                first,
                Event::Failed {
                    retry_at: Some(_),
                    ..
                }
            ),
            "{first:?}"
        );
        let second = events.recv_timeout(Duration::from_secs(20)).unwrap();
        assert!(matches!(second, Event::Installed { .. }), "{second:?}");
        assert_eq!(m.status(&key).unwrap().state, State::Installed);
        assert_eq!(
            server.ranged.load(Ordering::SeqCst),
            1,
            "resumed with Range"
        );
        assert_eq!(
            std::fs::read(root.join("models/test-model.onnx")).unwrap(),
            data
        );
        assert!(!root.join("models/test-model.onnx.partial").exists());
        assert!(is_installed(res, &root.join("models")));
        // Manifest round trip.
        let man = read_manifest(&manifest_path(res, &root.join("models"))).unwrap();
        assert_eq!(man.id, "model:test-model");
        assert_eq!(man.files, ["test-model.onnx"]);
        assert_eq!(man.sha256, [res.parts[0].sha256]);
        // Installed: queueing again does nothing.
        let before = server.requests.load(Ordering::SeqCst);
        m.enqueue(Job::into_dir(res, root.join("models")));
        m.shutdown();
        assert_eq!(server.requests.load(Ordering::SeqCst), before);
    }

    #[test]
    fn hash_mismatch_deletes_the_file_and_is_not_retried() {
        let data = body();
        let server = serve(data.clone(), false);
        let res = model_resource(&server.url, &data, Some("0".repeat(64)));
        let root = tmp("hash");
        let opts = ManagerOptions {
            retry: true,
            ..ManagerOptions::new(root.to_path_buf())
        };
        let m = Manager::start(opts);
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
        match &st[0].state {
            State::Failed {
                error, retry_at, ..
            } => {
                assert!(error.contains("hash mismatch"), "{error}");
                assert_eq!(*retry_at, None, "no automatic retry");
            }
            other => panic!("{other:?}"),
        }
        let models = root.join("models");
        assert!(!models.join("test-model.onnx").exists());
        assert!(!models.join("test-model.onnx.partial").exists());
        assert!(!is_installed(res, &models));
    }

    #[test]
    fn lock_contention_and_install_all() {
        let root = tmp("lock");
        let held = DownloadLock::try_acquire(&root)
            .unwrap()
            .expect("free lock");
        assert!(
            DownloadLock::try_acquire(&root).unwrap().is_none(),
            "a second handle must not get the lock"
        );
        let stop = AtomicBool::new(false);
        let err =
            DownloadLock::acquire(&root, Some(Duration::from_millis(300)), &stop).unwrap_err();
        assert!(err.downcast_ref::<LockBusy>().is_some());

        // A job waits for the lock and fails the attempt when it stays busy.
        let data = body();
        let server = serve(data.clone(), false);
        let res = model_resource(&server.url, &data, None);
        let opts = ManagerOptions {
            lock_wait: Some(Duration::from_millis(300)),
            ..ManagerOptions::new(root.to_path_buf())
        };
        let err = install_all(opts.clone(), vec![Job::into_dir(res, root.join("m"))]).unwrap_err();
        assert!(format!("{err:#}").contains("download lock"), "{err:#}");
        assert_eq!(server.requests.load(Ordering::SeqCst), 0);
        drop(held);
        let st = install_all(opts, vec![Job::into_dir(res, root.join("m"))]).unwrap();
        assert_eq!(st[0].state, State::Installed);
    }

    #[test]
    fn https_only() {
        assert!(check_url("https://example.com/x").is_ok());
        assert!(check_url("http://127.0.0.1:8080/x").is_ok());
        let e = check_url("http://example.com/x").unwrap_err();
        assert!(!retryable(&e));
        assert!(retryable(&anyhow!("connection reset")));
    }

    /// Run one job without retries; the final state.
    fn run_once(res: &'static Resource, root: &Path) -> State {
        let m = Manager::start(ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_millis(10),
            ..ManagerOptions::new(root)
        });
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
        m.shutdown();
        st[0].state.clone()
    }

    fn failed_permanently(state: &State, text: &str) {
        match state {
            State::Failed {
                error, retry_at, ..
            } => {
                assert!(error.contains(text), "expected {text:?} in: {error}");
                assert_eq!(*retry_at, None, "must not be retried: {error}");
            }
            other => panic!("{other:?}"),
        }
    }

    fn nothing_left(root: &Path) {
        let models = root.join("models");
        assert!(!models.join("test-model.onnx").exists());
        assert!(!models.join("test-model.onnx.partial").exists());
    }

    /// The ONNX Runtime CUDA flavor comes from an Azure DevOps feed that answers 303 with a
    /// signed blob URL on another host. The redirect is followed (any https host: there is no
    /// host list), an interrupted transfer resumes by asking the pinned URL again (the `Range`
    /// header crosses the redirect), the whole file is hashed, and the signed URL reaches
    /// neither the failure text nor the published status.
    #[test]
    fn a_cross_host_signed_redirect_resumes_and_stays_out_of_the_status() {
        let data = body();
        let blob = serve(data.clone(), true);
        let feed = serve_with(
            Vec::new(),
            Mode {
                redirect_always: Some(format!("{}?sv=2019-07-07&{SIGNATURE}", blob.url)),
                ..Mode::default()
            },
        );
        // `localhost` plays the feed, `127.0.0.1` the blob store.
        let feed_url = feed.url.replace("127.0.0.1", "localhost");
        let res = model_resource(&feed_url, &data, None);
        let root = tmp("signed-redirect");
        let opts = ManagerOptions {
            backoff: |_| Duration::from_millis(10),
            retry: true,
            ..ManagerOptions::new(root.to_path_buf())
        };
        let m = Manager::start(opts);
        let events = m.subscribe();
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        match events.recv_timeout(Duration::from_secs(20)).unwrap() {
            Event::Failed {
                error,
                retry_at: Some(_),
                ..
            } => {
                assert!(!error.contains(SIGNATURE), "{error}");
                assert!(!error.contains("sv="), "{error}");
            }
            other => panic!("the cut transfer must fail and retry: {other:?}"),
        }
        let second = events.recv_timeout(Duration::from_secs(20)).unwrap();
        assert!(matches!(second, Event::Installed { .. }), "{second:?}");
        assert_eq!(m.status(&key).unwrap().state, State::Installed);
        assert_eq!(
            feed.requests.load(Ordering::SeqCst),
            2,
            "the resume asks the pinned URL again"
        );
        assert_eq!(blob.ranged.load(Ordering::SeqCst), 1, "resumed with Range");
        assert_eq!(
            std::fs::read(root.join("models/test-model.onnx")).unwrap(),
            data
        );
        let published = serde_json::to_string(&m.statuses()).unwrap();
        assert!(!published.contains(SIGNATURE), "{published}");
        assert!(!published.contains("sv="), "{published}");
    }

    /// The blob host refusing the signed URL (an expired signature answers 403) fails with the
    /// pinned feed URL in the error, never the signed one reqwest's status error would carry.
    #[test]
    fn a_refused_signed_redirect_names_only_the_pinned_url() {
        let data = body();
        let blob = serve_with(
            Vec::new(),
            Mode {
                refuse: Some("403 Forbidden"),
                ..Mode::default()
            },
        );
        let feed = serve_with(
            Vec::new(),
            Mode {
                redirect_always: Some(format!("{}?sv=2019-07-07&{SIGNATURE}", blob.url)),
                ..Mode::default()
            },
        );
        let feed_url = feed.url.replace("127.0.0.1", "localhost");
        let res = model_resource(&feed_url, &data, None);
        let root = tmp("signed-refused");
        let opts = ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_millis(10),
            max_attempts: Some(3),
            ..ManagerOptions::new(root.to_path_buf())
        };
        let state = run_with(opts, res, &root);
        let State::Failed {
            error, retry_at, ..
        } = &state
        else {
            panic!("a 403 must fail: {state:?}");
        };
        assert_eq!(*retry_at, None, "gave up: {error}");
        assert!(error.contains("403"), "{error}");
        assert!(error.contains(&feed_url), "{error}");
        assert!(!error.contains(SIGNATURE), "{error}");
        assert!(!error.contains("sv="), "{error}");
        assert_eq!(
            blob.requests.load(Ordering::SeqCst),
            3,
            "retried, as on a CDN"
        );
        nothing_left(&root);
    }

    /// RS-01: a redirect to a non-https host is refused (permanently); one to the loopback
    /// test server is followed (test build only).
    #[test]
    fn redirects_off_https_are_refused() {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                redirect_first: Some("http://example.com/file.bin".into()),
                ..Mode::default()
            },
        );
        let res = model_resource(&server.url, &data, None);
        let root = tmp("redirect-http");
        failed_permanently(&run_once(res, &root), "redirect");
        nothing_left(&root);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);

        // Loopback http is allowed in this build; the final URL is checked too.
        let target = serve(data.clone(), false);
        let front = serve_with(
            Vec::new(),
            Mode {
                redirect_first: Some(target.url.clone()),
                ..Mode::default()
            },
        );
        let res = model_resource(&front.url, &data, None);
        let root = tmp("redirect-ok");
        assert_eq!(run_once(res, &root), State::Installed);
        assert_eq!(target.requests.load(Ordering::SeqCst), 1);
        assert!(url_allowed("https://x/y") && !url_allowed("http://x/y"));
        assert!(!url_allowed("ftp://127.0.0.1:1/x"));
    }

    /// RS-05: a `Content-Length` larger than the pin fails before streaming; a body without
    /// a length that keeps coming past the pin fails during; neither is retried, nothing
    /// stays on disk.
    #[test]
    fn oversize_bodies_fail_permanently() {
        let data = body();
        for mode in [
            Mode {
                extra_announced: 100,
                ..Mode::default()
            },
            Mode {
                extra_silent: 100,
                no_length: true,
                ..Mode::default()
            },
        ] {
            let server = serve_with(data.clone(), mode);
            let res = model_resource(&server.url, &data, None);
            let root = tmp("oversize");
            failed_permanently(&run_once(res, &root), "size mismatch");
            nothing_left(&root);
            assert_eq!(server.requests.load(Ordering::SeqCst), 1, "no retry");
        }
        // A pin smaller than the file: Content-Length catches it before any byte is read.
        let server = serve(data.clone(), false);
        let mut part = *model_resource(&server.url, &data, None)
            .parts
            .first()
            .unwrap();
        part.size = 10;
        let res: &'static Resource = Box::leak(Box::new(Resource {
            parts: Box::leak(vec![part].into_boxed_slice()),
            ..*model_resource(&server.url, &data, None)
        }));
        let root = tmp("oversize-pin");
        failed_permanently(&run_once(res, &root), "size mismatch");
        nothing_left(&root);
    }

    /// RS-15: a resumed download is hashed as a whole; when the upstream file changed between
    /// the two halves the stitched file is rejected and deleted (a 206 with another total is
    /// a size mismatch; the same size with other bytes is a hash mismatch).
    #[test]
    fn resumed_download_is_hashed_as_a_whole() {
        let data = body();
        let mut other = data.clone();
        for b in other.iter_mut().skip(data.len() / 2 + 7).take(64) {
            *b ^= 0xff;
        }
        let server = serve_with(
            data.clone(),
            Mode {
                cut_first: true,
                ranged_body: Some(other),
                ..Mode::default()
            },
        );
        let res = model_resource(&server.url, &data, None);
        let root = tmp("resume-hash");
        failed_permanently(&run_once(res, &root), "hash mismatch");
        nothing_left(&root);
        assert_eq!(server.ranged.load(Ordering::SeqCst), 1);

        // Another total in the Content-Range: refused before streaming, partial removed.
        let mut longer = data.clone();
        longer.extend_from_slice(&[1u8; 1000]);
        let server = serve_with(
            data.clone(),
            Mode {
                cut_first: true,
                ranged_body: Some(longer),
                ..Mode::default()
            },
        );
        let res = model_resource(&server.url, &data, None);
        let root = tmp("resume-size");
        failed_permanently(&run_once(res, &root), "size mismatch");
        nothing_left(&root);
    }

    /// RS-04: a worker that dies (here: panics on a job) fails every job it will never run,
    /// later enqueues fail at once, and `wait(None)` returns instead of hanging.
    #[test]
    fn dead_worker_fails_jobs_instead_of_leaving_them_queued() {
        let data = body();
        let root = tmp("dead");
        let panicking: &'static Resource = Box::leak(Box::new(Resource {
            id: TEST_PANIC_ID,
            ..*model_resource("http://127.0.0.1:9/x", &data, None)
        }));
        let other = model_resource("http://127.0.0.1:9/y", &data, None);
        let m = Manager::start(ManagerOptions {
            retry: true,
            ..ManagerOptions::new(root.to_path_buf())
        });
        let events = m.subscribe();
        let k1 = m.enqueue(Job::into_dir(panicking, root.join("a")));
        let k2 = m.enqueue(Job::into_dir(other, root.join("b")));
        let st = m.wait(&[k1.clone(), k2.clone()], None);
        assert_eq!(st.len(), 2);
        for s in &st {
            match &s.state {
                State::Failed {
                    error, retry_at, ..
                } => {
                    assert!(error.contains("download worker stopped"), "{error}");
                    assert!(error.contains("panicked"), "{error}");
                    assert_eq!(*retry_at, None);
                }
                other => panic!("{other:?}"),
            }
        }
        assert!(!m.is_alive());
        let ev = events.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(matches!(ev, Event::Failed { retry_at: None, .. }), "{ev:?}");
        // A later job fails at once.
        let k3 = m.enqueue(Job::into_dir(other, root.join("c")));
        assert!(matches!(
            m.status(&k3).unwrap().state,
            State::Failed { retry_at: None, .. }
        ));
        m.shutdown();
    }

    /// RS-06: with `max_attempts` the service stops retrying an unreachable URL and names the
    /// manual command.
    #[test]
    fn retries_are_bounded_by_max_attempts() {
        // Held for the whole test and every connection closed unanswered. A port bound and
        // dropped can be handed to a parallel test's `serve`, which answers any path with the
        // same `body()`: the download then installs and that server counts a stray request.
        let dead = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = dead.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in dead.incoming() {
                drop(stream);
            }
        });
        let data = body();
        // A catalog id: the manual command only exists for what `fetch` can resolve.
        let res: &'static Resource = Box::leak(Box::new(Resource {
            id: "model:IPcam-general",
            ..*model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None)
        }));
        let root = tmp("bounded");
        let m = Manager::start(ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_millis(10),
            max_attempts: Some(3),
            ..ManagerOptions::new(root.to_path_buf())
        });
        let events = m.subscribe();
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(30)));
        match &st[0].state {
            State::Failed {
                error,
                retry_at,
                attempts,
            } => {
                assert_eq!(*retry_at, None);
                assert_eq!(*attempts, 3);
                assert!(error.contains("gave up after 3 attempts"), "{error}");
                assert!(
                    error.contains("blue-onyx-prism fetch --resource model:IPcam-general"),
                    "{error}"
                );
            }
            other => panic!("{other:?}"),
        }
        // `set` runs before `emit`, so `wait` can return before the last event is delivered:
        // receive the three attempts with a deadline instead of draining what is there now.
        let mut retried = Vec::new();
        while retried.len() < 3 {
            match events.recv_timeout(Duration::from_secs(10)) {
                Ok(ev) => retried.push(ev),
                Err(e) => panic!("{e}: {retried:?}"),
            }
        }
        assert!(
            events.recv_timeout(Duration::from_millis(200)).is_err(),
            "more than 3 attempts were reported"
        );
        // Queuing it again (the Download button) starts a new series.
        m.enqueue(Job::into_dir(res, root.join("models")));
        assert!(!m.status(&key).unwrap().state.is_final());
        m.shutdown();
    }

    const TOKEN: &str = "hf_NotARealTokenOnlyForManagerTests";
    /// A credential in the signed URL of the CDN.
    const SIGNATURE: &str = "X-Amz-Signature=abc123";
    const GATED_401: &str = "401 Unauthorized\r\nX-Error-Code: GatedRepo";
    const GATED_403: &str = "403 Forbidden\r\nX-Error-Code: GatedRepo";

    fn token() -> Option<HfToken> {
        HfToken::new(TOKEN, hf_token::TokenSource::Saved).ok()
    }

    /// `model_resource` under the id that marks a job gated.
    fn gated_resource(url: &str, data: &[u8]) -> &'static Resource {
        Box::leak(Box::new(Resource {
            id: crate::resources::catalog::SAM3_ID,
            ..*model_resource(url, data, None)
        }))
    }

    /// Options of a retrying service, with `host` as the Hugging Face host.
    fn gated_opts(root: &Path, host: &str) -> ManagerOptions {
        ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_millis(10),
            max_attempts: Some(3),
            hf: HfAuth {
                host: host.to_string(),
                token: Arc::new(token),
            },
            ..ManagerOptions::new(root)
        }
    }

    fn run_with(opts: ManagerOptions, res: &'static Resource, root: &Path) -> State {
        let m = Manager::start(opts);
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
        m.shutdown();
        st[0].state.clone()
    }

    /// The measured refusals (401 no or bad token, 403 not approved) stop after one attempt, say
    /// what to do, and hold no token.
    #[test]
    fn gated_refusals_stop_after_one_attempt() {
        // Each answer points at the next step: a new token, or the repo page.
        for (line, words, next) in [
            (GATED_401, "hf-login", "huggingface.co/settings/tokens"),
            (GATED_403, "no access", "huggingface.co/facebook/sam3"),
        ] {
            let data = body();
            let server = serve_with(
                data.clone(),
                Mode {
                    refuse: Some(line),
                    ..Mode::default()
                },
            );
            let res = gated_resource(&server.url, &data);
            let root = tmp("gated");
            let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
            failed_permanently(&state, words);
            assert_eq!(server.requests.load(Ordering::SeqCst), 1, "one attempt");
            let State::Failed {
                error, attempts, ..
            } = &state
            else {
                panic!("{state:?}")
            };
            assert_eq!(*attempts, 1);
            assert!(error.contains(next), "{error}");
            assert!(!error.contains(TOKEN), "{error}");
        }
    }

    /// No token at all: the 401 sends the user to the repo page first, then to `hf-login`.
    #[test]
    fn a_refusal_without_a_token_names_the_repo_and_the_login() {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                refuse: Some(GATED_401),
                ..Mode::default()
            },
        );
        let res = gated_resource(&server.url, &data);
        let root = tmp("gated-anon");
        let mut opts = gated_opts(&root, "127.0.0.1");
        opts.hf.token = Arc::new(|| None);
        let state = run_with(opts, res, &root);
        failed_permanently(&state, "huggingface.co/facebook/sam3");
        failed_permanently(&state, "hf-login");
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        let heads = server.heads.lock_recover();
        assert!(!heads[0].to_ascii_lowercase().contains("authorization"));
    }

    /// The same statuses from a host that is not Hugging Face count only with the header.
    #[test]
    fn a_gated_header_is_a_refusal_from_any_host() {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                refuse: Some(GATED_403),
                ..Mode::default()
            },
        );
        let res = gated_resource(&server.url, &data);
        let root = tmp("gated-any-host");
        let state = run_with(gated_opts(&root, "huggingface.co"), res, &root);
        failed_permanently(&state, "no access");
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    }

    /// An expired signed URL: the CDN's plain 403 is an ordinary failure, retried up to the limit,
    /// and the signature reaches neither the state nor the error.
    #[test]
    fn a_cdn_403_stays_retryable_and_hides_the_signed_url() {
        let data = body();
        let cdn = serve_with(
            data.clone(),
            Mode {
                refuse: Some("403 Forbidden"),
                ..Mode::default()
            },
        );
        let signed = format!("{}?{SIGNATURE}", cdn.url);
        let front = serve_with(
            Vec::new(),
            Mode {
                redirect_always: Some(signed),
                ..Mode::default()
            },
        );
        // `localhost` plays huggingface.co, `127.0.0.1` the CDN.
        let front_url = front.url.replace("127.0.0.1", "localhost");
        let res = gated_resource(&front_url, &data);
        let root = tmp("cdn-403");
        let state = run_with(gated_opts(&root, "localhost"), res, &root);
        match &state {
            State::Failed {
                error,
                retry_at,
                attempts,
            } => {
                assert_eq!(*retry_at, None, "gave up");
                assert_eq!(*attempts, 3, "ordinary failure: retried");
                assert!(error.contains("gave up after 3 attempts"), "{error}");
                assert!(error.contains("403"), "{error}");
                assert!(!error.contains("X-Amz"), "{error}");
                assert!(!error.contains(TOKEN), "{error}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(cdn.requests.load(Ordering::SeqCst), 3);
    }

    /// The token goes to the Hugging Face host and stops at the redirect to the CDN.
    #[test]
    fn the_token_does_not_cross_hosts() {
        let data = body();
        let cdn = serve(data.clone(), false);
        let front = serve_with(
            Vec::new(),
            Mode {
                redirect_always: Some(format!("{}?{SIGNATURE}", cdn.url)),
                ..Mode::default()
            },
        );
        let front_url = front.url.replace("127.0.0.1", "localhost");
        let res = gated_resource(&front_url, &data);
        let root = tmp("cross-host");
        assert_eq!(
            run_with(gated_opts(&root, "localhost"), res, &root),
            State::Installed
        );
        let sent = front.heads.lock_recover();
        assert!(sent[0].contains(&format!("Bearer {TOKEN}")), "{}", sent[0]);
        let got = cdn.heads.lock_recover();
        assert_eq!(got.len(), 1);
        assert!(!got[0].contains(TOKEN), "{}", got[0]);
        assert!(
            !got[0].to_ascii_lowercase().contains("authorization"),
            "{}",
            got[0]
        );
    }

    /// Same host name, other port: reqwest counts that as another host too.
    #[test]
    fn the_token_does_not_cross_ports() {
        let data = body();
        let cdn = serve(data.clone(), false);
        let front = serve_with(
            Vec::new(),
            Mode {
                redirect_always: Some(cdn.url.clone()),
                ..Mode::default()
            },
        );
        let res = gated_resource(&front.url, &data);
        let root = tmp("cross-port");
        assert_eq!(
            run_with(gated_opts(&root, "127.0.0.1"), res, &root),
            State::Installed
        );
        assert!(front.heads.lock_recover()[0].contains(TOKEN));
        assert!(!cdn.heads.lock_recover()[0].contains(TOKEN));
    }

    #[test]
    fn only_gated_resources_on_the_hugging_face_host_send_a_token() {
        // An ordinary resource, on that very host.
        let data = body();
        let server = serve(data.clone(), false);
        let res = model_resource(&server.url, &data, None);
        let root = tmp("plain");
        assert_eq!(
            run_with(gated_opts(&root, "127.0.0.1"), res, &root),
            State::Installed
        );
        assert!(!server.heads.lock_recover()[0].contains(TOKEN));

        // A gated resource on another host.
        let server = serve(data.clone(), false);
        let res = gated_resource(&server.url, &data);
        let root = tmp("other-host");
        assert_eq!(
            run_with(gated_opts(&root, "huggingface.co"), res, &root),
            State::Installed
        );
        assert!(!server.heads.lock_recover()[0].contains(TOKEN));
    }

    /// A login made between two attempts counts on the second.
    #[test]
    fn the_token_is_read_again_for_every_attempt() {
        let data = body();
        let server = serve(data.clone(), true);
        let res = gated_resource(&server.url, &data);
        let root = tmp("reread");
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let mut opts = gated_opts(&root, "127.0.0.1");
        opts.hf.token = Arc::new(move || {
            let n = seen.fetch_add(1, Ordering::SeqCst);
            HfToken::new(&format!("token-{n}"), hf_token::TokenSource::Saved).ok()
        });
        assert_eq!(run_with(opts, res, &root), State::Installed);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        let heads = server.heads.lock_recover();
        assert!(heads[0].contains("Bearer token-0"), "{}", heads[0]);
        assert!(heads[1].contains("Bearer token-1"), "{}", heads[1]);
    }

    /// A folder already holding the files is adopted by hash: no request and no token read, and
    /// the wait shows as verifying.
    #[test]
    fn a_folder_on_disk_is_adopted_by_hash_with_no_request() {
        let data = body();
        let server = serve(data.clone(), false);
        let res = gated_resource(&server.url, &data);
        let root = tmp("adopt");
        let models = root.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("test-model.onnx"), &data).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let verifying = Arc::new(AtomicUsize::new(0));
        let hits = Arc::clone(&verifying);
        let mut opts = gated_opts(&root, "127.0.0.1");
        opts.hf.token = Arc::new(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            None
        });
        opts.on_progress = Some(Arc::new(move |s: &Status| {
            if s.state == State::Verifying {
                hits.fetch_add(1, Ordering::SeqCst);
            }
        }));
        assert_eq!(run_with(opts, res, &root), State::Installed);
        assert_eq!(server.requests.load(Ordering::SeqCst), 0, "no request");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "no token needed");
        assert_eq!(verifying.load(Ordering::SeqCst), 1);
        assert!(is_installed(res, &models));
    }

    /// A wrong file at the pinned size is not adopted: it goes to the download, here refused.
    #[test]
    fn a_wrong_file_is_not_adopted() {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                refuse: Some(GATED_401),
                ..Mode::default()
            },
        );
        let res = gated_resource(&server.url, &data);
        let root = tmp("adopt-wrong");
        let models = root.join("models");
        std::fs::create_dir_all(&models).unwrap();
        std::fs::write(models.join("test-model.onnx"), vec![0u8; data.len()]).unwrap();
        let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
        failed_permanently(&state, "hf-login");
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        assert!(!is_installed(res, &models));
    }

    #[test]
    fn signed_urls_lose_their_query_in_messages() {
        assert_eq!(without_query("http://x/y?sig=1&b=2"), "http://x/y");
        assert_eq!(without_query("http://x/y#f"), "http://x/y");
        assert_eq!(without_query("http://x/y"), "http://x/y");
    }

    /// A redirect off https to a signed URL is refused without repeating the signature.
    #[test]
    fn a_refused_redirect_hides_the_signature() {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                redirect_first: Some(format!("http://example.com/f?{SIGNATURE}")),
                ..Mode::default()
            },
        );
        let res = gated_resource(&server.url, &data);
        let root = tmp("redirect-signed");
        let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
        failed_permanently(&state, "redirect");
        let State::Failed { error, .. } = &state else {
            panic!("{state:?}")
        };
        assert!(!error.contains("X-Amz"), "{error}");
    }

    /// The give-up text never offers a command that would answer "unknown resource".
    #[test]
    fn the_give_up_text_only_names_what_fetch_can_resolve() {
        let sam3 = crate::resources::catalog::autolabel_weights("sam3").unwrap();
        let here = Platform::current();
        assert!(crate::resources::catalog::find(sam3.id, here.os, here.arch).is_none());
        let advice = retry_advice(sam3);
        assert!(!advice.contains("fetch"), "{advice}");
        assert!(!advice.contains("Config page"), "{advice}");
        assert!(!advice.contains("autolabel:sam3"), "{advice}");

        let model = crate::resources::catalog::model("IPcam-general").unwrap();
        assert!(retry_advice(model).contains("fetch --resource model:IPcam-general"));
    }

    /// RS-10: hashing stops as soon as the stop flag is set.
    #[test]
    fn hashing_stops_on_the_stop_flag() {
        let root = tmp("hash-stop");
        let f = root.join("big.bin");
        std::fs::write(&f, vec![7u8; 3 << 20]).unwrap();
        let stop = AtomicBool::new(false);
        assert_eq!(
            sha256_file_until(&f, &stop).unwrap(),
            sha256_file(&f).unwrap()
        );
        stop.store(true, Ordering::SeqCst);
        let e = sha256_file_until(&f, &stop).unwrap_err();
        assert!(format!("{e:#}").contains("cancelled"), "{e:#}");
    }

    #[test]
    fn fetch_command_adds_allow_large_for_large_resources() {
        let data = body();
        let small = model_resource("https://x/y", &data, None);
        assert_eq!(
            fetch_command(small),
            "blue-onyx-prism fetch --resource model:test-model"
        );
        let mut part = small.parts[0];
        part.size = crate::resources::catalog::LARGE_DOWNLOAD_BYTES + 1;
        let large: &'static Resource = Box::leak(Box::new(Resource {
            parts: Box::leak(vec![part].into_boxed_slice()),
            ..*small
        }));
        assert!(fetch_command(large).ends_with(" --allow-large"));
    }

    #[test]
    fn content_range_parsing() {
        let r = |v: &str| {
            let resp = axum::http::Response::builder()
                .header("Content-Range", v)
                .body("")
                .unwrap();
            content_range(&reqwest::Response::from(resp))
        };
        assert_eq!(r("bytes 100-299/300"), Some((100, 300)));
        assert_eq!(r("bytes 0-0/*"), None);
        assert_eq!(r("items 1-2/3"), None);
        assert_eq!(r("bytes x-2/3"), None);
    }

    /// A served ONNX Runtime archive (a catalog entry with its one part pointed at `url`).
    fn runtime_resource(url: &str, archive: &[u8]) -> &'static Resource {
        let base = crate::resources::catalog::onnxruntime(
            "linux",
            "x86_64",
            crate::resources::Flavor::Cpu,
        )
        .unwrap();
        let part = Part {
            url: leak(url.to_string()),
            sha256: leak(sha_hex(archive)),
            size: archive.len() as u64,
            ..base.parts[0]
        };
        Box::leak(Box::new(Resource {
            parts: Box::leak(vec![part].into_boxed_slice()),
            ..*base
        }))
    }

    /// A package shaped like the catalog's (the `Microsoft.ML.OnnxRuntime` NuGet) holding one
    /// Linux x64 ONNX Runtime library of `content`.
    fn runtime_archive(content: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        z.start_file(
            "runtimes/linux-x64/native/libonnxruntime.so",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
        z.write_all(content).unwrap();
        z.finish().unwrap().into_inner()
    }

    /// R6: a runtime library gone or cut short while `.installed.json` stays is no install: the
    /// same Download fetches it again, also on a manager that remembers it as Installed.
    #[test]
    fn a_runtime_that_lost_a_file_is_downloaded_again() {
        const LIBRARY: &[u8] = b"the runtime library";
        let archive = runtime_archive(LIBRARY);
        let server = serve(archive.clone(), false);
        let res = runtime_resource(&server.url, &archive);
        let root = tmp("repair");
        let dir = root.join("onnxruntime/cpu");
        let library = dir.join("libonnxruntime.so");
        let m = Manager::start(ManagerOptions::new(root.to_path_buf()));
        let install = || {
            let key = m.enqueue(Job::new(res, &root));
            let done = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
            assert_eq!(done[0].state, State::Installed, "{done:?}");
        };
        install();
        assert!(is_installed(res, &dir));
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        install();
        assert_eq!(server.requests.load(Ordering::SeqCst), 1, "nothing to do");

        std::fs::remove_file(&library).unwrap();
        assert!(!is_installed(res, &dir), "a listed file is gone");
        assert_eq!(
            install_damage(&dir.join(MANIFEST_FILE), &dir).as_deref(),
            Some("libonnxruntime.so is missing")
        );
        install();
        assert_eq!(std::fs::read(&library).unwrap(), LIBRARY);
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);

        std::fs::write(&library, b"cut").unwrap();
        assert!(!is_installed(res, &dir), "a listed file has another size");
        let damage = install_damage(&dir.join(MANIFEST_FILE), &dir).unwrap();
        assert!(
            damage.contains("3 bytes") && damage.contains(&format!("{} bytes", LIBRARY.len())),
            "{damage}"
        );
        install();
        assert_eq!(std::fs::read(&library).unwrap(), LIBRARY);
        assert_eq!(server.requests.load(Ordering::SeqCst), 3);

        // What an install does not list does not matter.
        std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
        assert!(is_installed(res, &dir));
        m.shutdown();
    }

    /// RA resources-11: an update staged beside an install that is gone (deleted by hand) is no
    /// install: the download runs, installs, and the stale staged copy goes. `keep_downloads`
    /// marks the archive it keeps.
    #[test]
    fn a_staged_update_without_its_install_is_downloaded_again() {
        const LIBRARY: &[u8] = b"the runtime library";
        let archive = runtime_archive(LIBRARY);
        let server = serve(archive.clone(), false);
        let res = runtime_resource(&server.url, &archive);
        let root = tmp("pending-alone");
        let dir = root.join(res.dest);
        let pending = super::super::in_use::pending_dir(&dir).unwrap();
        std::fs::create_dir_all(&pending).unwrap();
        std::fs::write(pending.join("lib.bin"), b"x").unwrap();
        let m = Manifest {
            id: res.id.into(),
            version: res.version.into(),
            sha256: Vec::new(),
            files: vec!["lib.bin".into()],
        };
        write_manifest(&pending.join(MANIFEST_FILE), &m, &pending).unwrap();
        let mut job = Job::new(res, &root);
        job.keep_downloads = true;
        let st = install_all(ManagerOptions::new(root.to_path_buf()), vec![job]).unwrap();
        assert_eq!(st[0].state, State::Installed);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::fs::read(dir.join("libonnxruntime.so")).unwrap(),
            LIBRARY
        );
        assert!(!pending.exists());
        let kept = root.join(DOWNLOADS_DIR).join(res.parts[0].file_name);
        assert!(kept.is_file());
        assert!(super::super::leftovers::keep_marker(&kept).is_file());
    }

    /// Manifests from before the sizes: every listed file must exist, any size goes; one that
    /// lists no files stays as trusted as it always was.
    #[test]
    fn older_manifests_check_what_they_can() {
        let res = crate::resources::catalog::onnxruntime(
            "linux",
            "x86_64",
            crate::resources::Flavor::Cpu,
        )
        .unwrap();
        let dir = tmp("old-manifest");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(MANIFEST_FILE);
        let manifest = |files: Vec<&str>| {
            serde_json::to_vec(&Manifest {
                id: res.id.to_string(),
                version: res.version.to_string(),
                sha256: Vec::new(),
                files: files.into_iter().map(str::to_string).collect(),
            })
            .unwrap()
        };
        std::fs::write(&path, manifest(vec![])).unwrap();
        assert!(is_installed(res, &dir), "no files listed");
        std::fs::write(&path, manifest(vec!["lib.so", "sub/x.txt"])).unwrap();
        assert!(!is_installed(res, &dir));
        std::fs::write(dir.join("lib.so"), b"any").unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/x.txt"), b"size").unwrap();
        assert!(is_installed(res, &dir));
        assert_eq!(install_damage(&path, &dir), None);
        assert_eq!(install_damage(&dir.join("absent.json"), &dir), None);
    }

    /// The sizes are extra data in the file: [`read_manifest`] and the older struct read it, an
    /// entry for a file a model install does not hold is skipped when written, and a model file
    /// is checked like a runtime's.
    #[test]
    fn manifests_record_the_sizes_of_their_files() {
        let data = body();
        let server = serve(data.clone(), false);
        let res = model_resource(&server.url, &data, None);
        let root = tmp("sizes");
        let models = root.join("models");
        install_all(
            ManagerOptions::new(root.to_path_buf()),
            vec![Job::into_dir(res, models.clone())],
        )
        .unwrap();
        let path = manifest_path(res, &models);
        let stored: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["sizes"]["test-model.onnx"], data.len());
        assert_eq!(
            stored["id"], res.id,
            "the manifest's fields stay at the top"
        );
        assert_eq!(read_manifest(&path).unwrap().files, ["test-model.onnx"]);
        std::fs::write(models.join("test-model.onnx"), b"short").unwrap();
        assert!(!is_installed(res, &models));
    }

    /// An ONNX Runtime archive from local files: extracted into staging, swapped into place,
    /// manifest + flavor.txt written, marked active; a second install replaces the first.
    #[test]
    fn local_archive_install_and_swap() {
        let root = tmp("swap");
        // The catalog's Linux CPU package is the multi-platform `Microsoft.ML.OnnxRuntime` NuGet.
        let archive = root.join("ort.nupkg");
        let make = |content: &[u8]| {
            use std::io::Write;
            let f = std::fs::File::create(&archive).unwrap();
            let mut z = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            for (name, data) in [
                ("runtimes/linux-x64/native/libonnxruntime.so", content),
                ("runtimes/win-x64/native/onnxruntime.dll", b"other platform"),
            ] {
                z.start_file(name, opts).unwrap();
                z.write_all(data).unwrap();
            }
            z.finish().unwrap();
        };
        let res = crate::resources::catalog::onnxruntime(
            "linux",
            "x86_64",
            crate::resources::Flavor::Cpu,
        )
        .unwrap();
        assert_eq!(res.platform, Some(Platform::LINUX_X64));
        let job = || Job {
            local_archives: Some(vec![archive.clone()]),
            activate_ort: true,
            ..Job::new(res, &root)
        };
        make(b"v1");
        install_all(ManagerOptions::new(root.to_path_buf()), vec![job()]).unwrap();
        let dir = root.join("onnxruntime/cpu");
        assert_eq!(std::fs::read(dir.join("libonnxruntime.so")).unwrap(), b"v1");
        assert_eq!(
            std::fs::read_to_string(dir.join("flavor.txt"))
                .unwrap()
                .trim(),
            "cpu"
        );
        let man = read_manifest(&dir.join(MANIFEST_FILE)).unwrap();
        assert_eq!(man.id, "onnxruntime-cpu");
        assert!(man.files.contains(&"libonnxruntime.so".to_string()));
        assert!(
            !dir.join("onnxruntime.dll").exists(),
            "only linux-x64 is taken"
        );
        assert_eq!(
            crate::backend::libs::read_active_flavor(&root.join("onnxruntime")).as_deref(),
            Some("cpu")
        );
        assert!(
            super::super::exclusively_ours(&dir, res.id),
            "a fresh install is ours alone, so the next one swaps it"
        );
        assert!(!is_merged(&dir.join(MANIFEST_FILE)));
        make(b"v2");
        install_all(ManagerOptions::new(root.to_path_buf()), vec![job()]).unwrap();
        assert_eq!(std::fs::read(dir.join("libonnxruntime.so")).unwrap(), b"v2");
        assert!(!is_merged(&dir.join(MANIFEST_FILE)), "swapped, not merged");
        let leftovers: Vec<_> = std::fs::read_dir(root.join("onnxruntime"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            // The in-use lock stays (see `in_use`); nothing else.
            .filter(|n| n.starts_with('.') && n != ".cpu.in-use")
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
    }

    /// QA-025: an ONNX Runtime installed twice (a pin bump) into a user `--dir` that holds other
    /// files is merged both times: the user's files stay, the library is updated, and the
    /// manifest says the install was merged.
    #[test]
    fn a_second_install_into_a_user_dir_keeps_its_files() {
        let root = crate::test_dirs::TempDir::new("mgr-user-dir");
        let user = root.join("shared");
        std::fs::create_dir_all(user.join("mine")).unwrap();
        std::fs::write(user.join("keep.txt"), b"mine").unwrap();
        std::fs::write(user.join("mine").join("notes.txt"), b"mine too").unwrap();
        let install = |content: &[u8], version: &'static str| {
            let archive = runtime_archive(content);
            let server = serve(archive.clone(), false);
            let res: &'static Resource = Box::leak(Box::new(Resource {
                version,
                ..*runtime_resource(&server.url, &archive)
            }));
            install_all(
                ManagerOptions::new(&*root),
                vec![Job::into_dir(res, user.clone())],
            )
            .unwrap();
            res
        };
        install(b"v1", "1");
        assert_eq!(
            std::fs::read(user.join("libonnxruntime.so")).unwrap(),
            b"v1"
        );
        assert!(is_merged(&user.join(MANIFEST_FILE)));
        let res = install(b"v2", "2");
        assert_eq!(
            std::fs::read(user.join("libonnxruntime.so")).unwrap(),
            b"v2"
        );
        assert_eq!(std::fs::read(user.join("keep.txt")).unwrap(), b"mine");
        assert!(user.join("mine").join("notes.txt").is_file());
        assert!(is_installed(res, &user));
        assert!(!super::super::exclusively_ours(&user, res.id));
    }

    /// QA-145 (resources-20): an ONNX Runtime merged into a shared folder that holds another
    /// flavor's install: the old flavor's libraries and markers go first (flavors never mix),
    /// everything else in the folder stays, and the manifest lists the new files. A second
    /// install merges again (the user's files survive; a swap would have dropped them, and
    /// leaves an `.<name>.old-<pid>` folder on the way).
    #[test]
    fn merge_into_a_shared_dir_keeps_foreign_files_and_drops_old_ort_libs() {
        let root = crate::test_dirs::TempDir::new("mgr-shared-ort");
        let shared = root.join("shared");
        std::fs::create_dir_all(shared.join("mine")).unwrap();
        let foreign = [
            "keep.txt",
            "libfoo.so",
            "onnxruntime.txt",
            "mine/libonnxruntime.so.1.20",
        ];
        for f in foreign {
            std::fs::write(shared.join(f), b"mine").unwrap();
        }
        let old_ort = [
            "libonnxruntime.so.1.20",
            "libonnxruntime_providers_cuda.so",
            "flavor.txt",
            "VERSION",
        ];
        for f in old_ort {
            std::fs::write(shared.join(f), b"old cuda install").unwrap();
        }
        let install = |content: &[u8], version: &'static str| {
            let archive = runtime_archive(content);
            let server = serve(archive.clone(), false);
            let res: &'static Resource = Box::leak(Box::new(Resource {
                version,
                ..*runtime_resource(&server.url, &archive)
            }));
            install_all(
                ManagerOptions::new(&*root),
                vec![Job::into_dir(res, shared.clone())],
            )
            .unwrap();
            res
        };
        let res = install(b"v1", "1");
        for f in old_ort.iter().filter(|f| f.starts_with("lib")) {
            assert!(!shared.join(f).exists(), "{f} of the old flavor is gone");
        }
        for f in foreign {
            assert_eq!(std::fs::read(shared.join(f)).unwrap(), b"mine", "{f}");
        }
        assert_eq!(
            std::fs::read_to_string(shared.join("flavor.txt"))
                .unwrap()
                .trim(),
            "cpu"
        );
        let manifest = shared.join(MANIFEST_FILE);
        assert!(is_merged(&manifest));
        let files = read_manifest(&manifest).unwrap().files;
        for f in ["libonnxruntime.so", "flavor.txt", "VERSION"] {
            assert!(files.iter().any(|x| x == f), "{f} in {files:?}");
        }
        assert!(
            !files.iter().any(|x| foreign.contains(&x.as_str())),
            "{files:?}"
        );
        assert!(is_installed(res, &shared));

        let res = install(b"v2", "2");
        assert_eq!(
            std::fs::read(shared.join("libonnxruntime.so")).unwrap(),
            b"v2"
        );
        for f in foreign {
            assert_eq!(std::fs::read(shared.join(f)).unwrap(), b"mine", "{f}");
        }
        assert!(is_merged(&manifest), "merged again, never swapped");
        assert!(is_installed(res, &shared));
        let aside: Vec<String> = std::fs::read_dir(&*root)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            // The in-use lock stays (see `in_use`); nothing else.
            .filter(|n| n.starts_with(".shared.") && n != ".shared.in-use")
            .collect();
        assert!(aside.is_empty(), "no swap left a folder aside: {aside:?}");
    }

    /// QA-025: the merge flag alone keeps a directory from being replaced as a whole: an install
    /// into a folder that was there before (empty) is merged, and stays "not ours alone" although
    /// it holds only our files; without the flag the same content is ours.
    #[test]
    fn an_install_into_an_existing_folder_is_never_ours_alone() {
        let root = crate::test_dirs::TempDir::new("mgr-merged-flag");
        let archive = runtime_archive(b"lib");
        let server = serve(archive.clone(), false);
        let res = runtime_resource(&server.url, &archive);
        let user = root.join("existing");
        std::fs::create_dir_all(&user).unwrap();
        install_all(
            ManagerOptions::new(&*root),
            vec![Job::into_dir(res, user.clone())],
        )
        .unwrap();
        let path = user.join(MANIFEST_FILE);
        assert!(is_merged(&path));
        assert!(!super::super::exclusively_ours(&user, res.id));
        let stored: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(stored["merged"], true);
        assert_eq!(read_manifest(&path).unwrap().id, res.id, "still readable");
        // The same files under a manifest without the flag (an older one) are ours alone.
        let m = read_manifest(&path).unwrap();
        write_manifest(&path, &m, &user).unwrap();
        assert!(super::super::exclusively_ours(&user, res.id));
        // Folder litter does not make it anyone else's; another file does.
        std::fs::write(user.join(".DS_Store"), b"x").unwrap();
        std::fs::write(user.join("libonnxruntime.so.partial"), b"x").unwrap();
        assert!(super::super::exclusively_ours(&user, res.id));
        assert!(!super::super::exclusively_ours(&user, "onnxruntime-cuda"));
        std::fs::write(user.join("keep.txt"), b"mine").unwrap();
        assert!(!super::super::exclusively_ours(&user, res.id));
    }

    /// QA-025: `setup-openvino --dest <dir> --archive` reinstalls every time (a local archive
    /// skips the "installed" check); into a folder holding other files both runs merge.
    #[test]
    fn a_local_openvino_archive_twice_into_a_user_dir_keeps_its_files() {
        let root = crate::test_dirs::TempDir::new("mgr-ov-dest");
        let archive = root.join("openvino.tgz");
        let make = |content: &[u8]| {
            let f = std::fs::File::create(&archive).unwrap();
            let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            let mut tar = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            h.set_size(content.len() as u64);
            h.set_mode(0o644);
            h.set_cksum();
            tar.append_data(
                &mut h,
                "openvino_toolkit/runtime/lib/intel64/libopenvino_c.so.2026.4.0",
                content,
            )
            .unwrap();
            tar.into_inner().unwrap().finish().unwrap();
        };
        let res = crate::resources::catalog::openvino_runtime("linux", "x86_64").unwrap();
        let dest = root.join("dest");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("keep.txt"), b"mine").unwrap();
        let lib = dest
            .join("runtime")
            .join("lib")
            .join("intel64")
            .join("libopenvino_c.so.2026.4.0");
        for content in [b"v1", b"v2"] {
            make(content);
            let job = Job {
                local_archives: Some(vec![archive.clone()]),
                ..Job::into_dir(res, dest.clone())
            };
            install_all(ManagerOptions::new(&*root), vec![job]).unwrap();
            assert_eq!(std::fs::read(&lib).unwrap(), content);
            assert_eq!(std::fs::read(dest.join("keep.txt")).unwrap(), b"mine");
        }
        assert!(is_merged(&dest.join(MANIFEST_FILE)));
    }

    /// Wait until `key`'s state passes `pred` (or fail after 30 s).
    fn wait_state(m: &Manager, key: &str, what: &str, pred: impl Fn(&State) -> bool) -> State {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            if let Some(st) = m.status(key)
                && pred(&st.state)
            {
                return st.state;
            }
            assert!(Instant::now() < until, "{what}: {:?}", m.status(key));
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn is_cancelled(state: &State) -> bool {
        matches!(state, State::Failed { error, retry_at: None, .. } if error == CANCELLED)
    }

    /// RA resources-4: cancelling the running download stops it at the next chunk (long before
    /// the slow link would finish), keeps the `.partial`, and a later enqueue resumes it.
    #[test]
    fn cancel_stops_the_running_download_and_keeps_the_partial() {
        let data = body();
        // 74 pieces of 4 KiB, 100 ms apart: ~7 s for the whole file.
        let server = serve_with(
            data.clone(),
            Mode {
                drip: Some(Duration::from_millis(100)),
                ..Mode::default()
            },
        );
        let res = model_resource(&server.url, &data, None);
        let root = tmp("cancel-running");
        let m = Manager::start(ManagerOptions {
            retry: true,
            ..ManagerOptions::new(root.to_path_buf())
        });
        let dir = root.join("models");
        let key = m.enqueue(Job::into_dir(res, dir.clone()));
        wait_state(
            &m,
            &key,
            "downloading",
            |s| matches!(s, State::Downloading { bytes, .. } if *bytes > 0),
        );
        let t = Instant::now();
        assert!(m.cancel(&key));
        let st = wait_state(&m, &key, "cancelled", |s| s.is_final());
        assert!(is_cancelled(&st), "{st:?}");
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
        let partial = dir.join("test-model.onnx.partial");
        let kept = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
        assert!(kept > 0 && kept < data.len() as u64, "{kept}");
        // Nothing to cancel any more, and nothing retries it.
        assert!(!m.cancel(&key));
        std::thread::sleep(Duration::from_millis(300));
        assert!(is_cancelled(&m.status(&key).unwrap().state));
        // Queued again it resumes and installs.
        m.enqueue(Job::into_dir(res, dir.clone()));
        let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(60)));
        assert_eq!(st[0].state, State::Installed, "{st:?}");
        assert!(server.ranged.load(Ordering::SeqCst) >= 1);
        assert_eq!(std::fs::read(dir.join("test-model.onnx")).unwrap(), data);
        m.shutdown();
    }

    /// A dead port: every attempt fails, retried after `backoff`. Returns the port and the
    /// number of connections it saw.
    fn dead_port() -> (u16, Arc<AtomicUsize>) {
        let dead = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = dead.local_addr().unwrap().port();
        let seen = Arc::new(AtomicUsize::new(0));
        let n = seen.clone();
        std::thread::spawn(move || {
            for stream in dead.incoming() {
                n.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
        });
        (port, seen)
    }

    /// RA resources-4: a cancelled retry is never attempted again.
    #[test]
    fn cancel_stops_the_retries() {
        let (port, seen) = dead_port();
        let data = body();
        let res = model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None);
        let root = tmp("cancel-retry");
        let m = Manager::start(ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_millis(300),
            ..ManagerOptions::new(root.to_path_buf())
        });
        let key = m.enqueue(Job::into_dir(res, root.join("models")));
        wait_state(&m, &key, "retrying", |s| {
            matches!(
                s,
                State::Failed {
                    retry_at: Some(_),
                    ..
                }
            )
        });
        assert!(m.cancel(&key));
        assert!(is_cancelled(&m.status(&key).unwrap().state));
        let tried = seen.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(1200));
        assert_eq!(
            seen.load(Ordering::SeqCst),
            tried,
            "retried after the cancel"
        );
        assert!(is_cancelled(&m.status(&key).unwrap().state));
        m.shutdown();
    }

    /// A waiter's give-up cancels only a job nobody else wants: not while another waiter or a
    /// plain enqueue (a Download button) wants it, and dropping a waiter cancels nothing.
    #[test]
    fn a_waiter_gives_up_only_its_own_job() {
        let (port, _) = dead_port();
        let data = body();
        let res = model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None);
        let root = tmp("waiters");
        let m = Manager::start(ManagerOptions {
            retry: true,
            backoff: |_| Duration::from_secs(60),
            ..ManagerOptions::new(root.to_path_buf())
        });
        let job = || Job::into_dir(res, root.join("models"));
        let live = |key: &str| !m.status(key).unwrap().state.is_final();
        // Two waiters: the first give-up leaves it to the second.
        let a = m.enqueue_waiting(job());
        let b = m.enqueue_waiting(job());
        let key = a.key().to_string();
        assert!(!a.give_up());
        assert!(live(&key));
        assert!(b.give_up());
        assert!(is_cancelled(&m.status(&key).unwrap().state));
        // A plain enqueue pins it: a waiter's give-up does not cancel it.
        let w = m.enqueue_waiting(job());
        m.enqueue(job());
        assert!(!w.give_up());
        assert!(live(&key));
        assert!(m.cancel(&key));
        // Dropped without a give-up: nothing is cancelled.
        let w = m.enqueue_waiting(job());
        drop(w);
        assert!(live(&key));
        m.shutdown();
    }

    /// Links planted at the names a download writes: the lock refuses, the manifest's temporary
    /// file and the keep marker replace the link; what a link names stays as it was.
    #[cfg(unix)]
    #[test]
    fn a_download_never_writes_through_a_planted_link() {
        let d = tmp("links");
        let target = d.join("theirs");
        let plant = |name: &str| {
            let at = d.join(name);
            std::os::unix::fs::symlink(&target, &at).unwrap();
            at
        };
        let unchanged = |what: &str| {
            assert_eq!(std::fs::read(&target).unwrap(), b"keep me", "{what}");
        };
        std::fs::write(&target, b"keep me").unwrap();

        plant(LOCK_FILE);
        let e = format!("{:#}", DownloadLock::try_acquire(&d).unwrap_err());
        assert!(e.contains("is a link"), "{e}");
        unchanged("the lock");

        let manifest = d.join(MANIFEST_FILE);
        plant(&format!("{MANIFEST_FILE}.tmp"));
        let m = Manifest {
            id: "x".into(),
            version: "1".into(),
            sha256: Vec::new(),
            files: Vec::new(),
        };
        write_manifest(&manifest, &m, &d).unwrap();
        unchanged("the manifest");
        assert!(std::fs::symlink_metadata(&manifest).unwrap().is_file());

        let keep = plant("a.zip.keep");
        super::super::leftovers::write_keep_marker(&keep).unwrap();
        unchanged("the keep marker");
    }

    /// A planted `.partial` link is replaced by a file of our own; its target is neither resumed
    /// nor overwritten.
    #[cfg(unix)]
    #[test]
    fn a_partial_that_is_a_link_is_downloaded_afresh() {
        let d = tmp("partial-link");
        let target = d.join("theirs");
        std::fs::write(&target, b"keep me").unwrap();
        let partial = d.join("m.onnx.partial");
        std::os::unix::fs::symlink(&target, &partial).unwrap();
        let (mut f, have) = open_partial(&partial, false).unwrap();
        f.write_all(b"model").unwrap();
        assert_eq!(have, 0);
        assert_eq!(std::fs::read(&target).unwrap(), b"keep me");
        assert_eq!(std::fs::read(&partial).unwrap(), b"model");
    }
}
