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
    // Model files that are all there were changed by the user, not lost: `place_files` keeps them.
    let own = res.kind == ResourceKind::Model
        && res
            .parts
            .iter()
            .all(|p| job.target.join(p.file_name).is_file());
    if !local
        && !own
        && let Some(damage) = install_damage(&manifest_path(res, &job.target), &job.target)
    {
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

/// Download `part` to `partial` (resuming what is there) and verify it; the caller puts it in
/// place. `progress` hears `base` plus the bytes of this part so far.
fn fetch_part(
    run: &JobRun<'_>,
    part: &crate::resources::catalog::Part,
    partial: &Path,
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
    verify(partial, part, &run.shared.abort)
}

/// `<file>.partial` beside where `part` goes in `dir`.
fn partial_of(dir: &Path, part: &crate::resources::catalog::Part) -> PathBuf {
    dir.join(format!("{}.partial", part.file_name))
}

/// Model files: all of them downloaded beside their places and verified, then put in place
/// ([`place_files`]); then the manifest.
fn install_files(run: &JobRun<'_>, progress: &mut dyn FnMut(u64, bool)) -> Result<()> {
    let (shared, job) = (run.shared, run.job);
    let res = job.resource;
    std::fs::create_dir_all(&job.target)
        .with_context(|| format!("creating {}", job.target.display()))?;
    let mut done = 0u64;
    let mut files = Vec::new();
    let mut fetched = Vec::new();
    for part in res.parts {
        let dest = job.target.join(part.file_name);
        // A file of the right size is about to be hashed: gigabytes, so it shows.
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == part.size) {
            shared.set(job, State::Verifying);
        }
        if file_matches(&dest, part.size, part.sha256, &shared.abort)? {
            done += part.size;
        } else {
            fetch_part(run, part, &partial_of(&job.target, part), done, progress)?;
            done += part.size;
            progress(done, true);
            fetched.push(part);
        }
        files.push(part.file_name.to_string());
    }
    place_files(res, &job.target, &fetched, &shared.abort, &rename_waiting)?;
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

/// Rename the verified `.partial` of each of `parts` into place in `dir`, after a model of the user's
/// own there got out of the way ([`keep_own_files`]). On an error before the first one is in place,
/// the user's files go back.
fn place_files(
    res: &Resource,
    dir: &Path,
    parts: &[&crate::resources::catalog::Part],
    stop: &AtomicBool,
    rename: Rename<'_>,
) -> Result<()> {
    let mut kept = Kept::default();
    let mut placed = false;
    let result = (|| -> Result<()> {
        if res.kind == ResourceKind::Model {
            keep_own_files(res, dir, parts, stop, rename, &mut kept)?;
        }
        for part in parts {
            let dest = dir.join(part.file_name);
            rename(&partial_of(dir, part), &dest)
                .with_context(|| format!("renaming to {}", dest.display()))?;
            placed = true;
        }
        Ok(())
    })();
    if result.is_err() && !placed {
        kept.put_back(rename);
    }
    result
}

/// How [`place_files`] renames (tests cut it off).
type Rename<'a> = &'a dyn Fn(&Path, &Path) -> std::io::Result<()>;

/// A rename that waits a moment for a program that has just looked at the file (Windows).
fn rename_waiting(from: &Path, to: &Path) -> std::io::Result<()> {
    use crate::fsx::{RENAME_ATTEMPTS, RENAME_PAUSE, rename_retrying};
    rename_retrying(from, to, RENAME_ATTEMPTS, RENAME_PAUSE)
}

/// What [`keep_own_files`] did so far.
#[derive(Default)]
struct Kept {
    /// Old and new place.
    moved: Vec<(PathBuf, PathBuf)>,
    copies: Vec<PathBuf>,
}

impl Kept {
    /// Undo it, the model first. When a file cannot go back, the rest stays with it, copies too.
    fn put_back(&self, rename: Rename<'_>) {
        for (from, to) in &self.moved {
            if from.symlink_metadata().is_ok() {
                return;
            }
            if let Err(e) = rename(to, from) {
                tracing::warn!("renaming {} back failed: {e}", to.display());
                return;
            }
            tracing::warn!("{} is back in its place", from.display());
        }
        for copy in &self.copies {
            let _ = std::fs::remove_file(copy);
        }
    }
}

/// Rename the user's own files among those a download of the model `res` replaces to
/// [`own_name`]s. With the `.onnx` go its [`SIDECARS`]: they are copied first and taken out of the
/// old place last, so that wherever a crash comes, the model has its class names, and the downloaded
/// one never gets the user's. What such a crash left in the old place gets the next number.
fn keep_own_files(
    res: &Resource,
    dir: &Path,
    parts: &[&crate::resources::catalog::Part],
    stop: &AtomicBool,
    rename: Rename<'_>,
    kept: &mut Kept,
) -> Result<()> {
    let Some(stem) = res.model_name() else {
        return Ok(());
    };
    let home = |ext: &str| dir.join(format!("{stem}.{ext}"));
    let there = |ext: &str| home(ext).symlink_metadata().is_ok();
    let is_part = |ext: &str| {
        let name = format!("{stem}.{ext}");
        res.parts.iter().any(|p| p.file_name == name)
    };
    // A part that is not downloaded now has the pinned hash.
    let own = |ext: &str| -> Result<bool> {
        let name = format!("{stem}.{ext}");
        let replaced = parts.iter().any(|p| p.file_name == name);
        Ok(there(ext) && (!is_part(ext) || replaced && !is_ours(res, dir, &name, stop)?))
    };
    let (model_there, own_model) = (there("onnx"), own("onnx")?);
    if stop.load(Ordering::Relaxed) {
        bail!("cancelled");
    }
    let n = free_own_number(dir, stem);
    let keep = |ext: &str, n: u32| -> Result<(PathBuf, PathBuf)> {
        let (from, to) = (home(ext), own_name(dir, stem, ext, n));
        rename(&from, &to).with_context(|| {
            format!(
                "{} is your own file, and it could not be renamed to {} to make room for the \
                 download (is a program using it?)",
                from.display(),
                to.display()
            )
        })?;
        tracing::warn!(
            "{}: {} was your own file; it is kept as {}",
            res.id,
            from.display(),
            to.display()
        );
        Ok((from, to))
    };
    if own_model {
        for ext in SIDECARS.into_iter().filter(|ext| home(ext).is_file()) {
            let (from, to) = (home(ext), own_name(dir, stem, ext, n));
            crate::fsx::copy_new(&from, &to)
                .with_context(|| format!("copying {} to {}", from.display(), to.display()))?;
            kept.copies.push(to);
        }
        kept.moved.push(keep("onnx", n)?);
    }
    for ext in SIDECARS {
        // Without a model there, a crash may have left it.
        if own(ext)? && (is_part(ext) || own_model || !model_there) {
            kept.moved.push(keep(ext, n)?);
        }
    }
    Ok(())
}

/// Whether `file` in `dir` is what an earlier install of `res` put there: our manifest lists it with
/// the hash it has. By hash, because a model trained again or an edited class file can have the same
/// size.
fn is_ours(res: &Resource, dir: &Path, file: &str, stop: &AtomicBool) -> Result<bool> {
    let recorded = read_manifest(&manifest_path(res, dir))
        .filter(|m| m.id == res.id)
        .and_then(|m| {
            let at = m.files.iter().position(|f| f == file)?;
            m.sha256.into_iter().nth(at)
        });
    let path = dir.join(file);
    match recorded {
        Some(sha256) if path.is_file() => Ok(sha256_file_until(&path, stop)? == sha256),
        _ => Ok(false),
    }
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
                    fetch_part(run, part, &partial, done, progress)?;
                    std::fs::rename(&partial, &file)
                        .with_context(|| format!("renaming to {}", file.display()))?;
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
mod tests;
