//! One job from its download to its place ([`run_job`], steps 1-6 of the manager's module docs):
//! plain files renamed into place once all are there, a model never over a file that is not ours
//! ([`refuse_not_ours`]); archives extracted into staging and swapped or merged in
//! ([`put_in_place`]).

use super::*;
use std::io::ErrorKind;

/// What every step of one job reads: the worker's state, its HTTP client and runtime, the job.
struct JobRun<'a> {
    shared: &'a Shared,
    client: &'a reqwest::Client,
    rt: &'a tokio::runtime::Runtime,
    job: &'a Job,
}

/// Install one job (steps 1-6 of the module docs).
pub(super) fn run_job(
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
                && super::super::in_use::staged_version(res.id, &job.target).as_deref()
                    == Some(job.version()))
    };
    if !local && already_done() {
        return Ok(());
    }
    let _lock = DownloadLock::acquire(&shared.opts.root, shared.opts.lock_wait, &shared.abort)?;
    if !local && already_done() {
        return Ok(());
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
        if !local {
            warn_of_damage(res, &job.target);
        }
        install_archives(&run, &mut progress)
    }
}

/// Say when files of an earlier install of `res` in `dir` went or changed.
fn warn_of_damage(res: &Resource, dir: &Path) {
    if let Some(damage) = install_damage(&manifest_path(res, dir), dir) {
        tracing::warn!(
            "{}: {damage} in {}, although its manifest lists it; antivirus or a manual delete \
             is the usual cause. Installing it again; if it comes back, exclude that folder from \
             the scanner",
            res.id,
            dir.display()
        );
    }
}

/// Download `part` to `partial` (resuming what is there) and verify it. `progress` hears `base` plus
/// the bytes of this part so far.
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

/// Plain files (models, benchmark images): those that are missing are downloaded beside their places
/// and verified, then all renamed into place; then the manifest. A model stops before that when a file
/// that is not ours is in the way ([`refuse_not_ours`]).
fn install_files(run: &JobRun<'_>, progress: &mut dyn FnMut(u64, bool)) -> Result<()> {
    let (shared, job) = (run.shared, run.job);
    let res = job.resource;
    let mut done = 0u64;
    let mut missing = Vec::new();
    for part in res.parts {
        let dest = job.target.join(part.file_name);
        // A file of the right size is about to be hashed: gigabytes, so it shows.
        if std::fs::metadata(&dest).is_ok_and(|m| m.len() == part.size) {
            shared.set(job, State::Verifying);
        }
        if file_matches(&dest, part.size, part.sha256, &shared.abort)? {
            done += part.size;
        } else {
            missing.push(part);
        }
    }
    let partial = |file: &str| job.target.join(format!("{file}.partial"));
    refuse_not_ours(res, &job.target, &missing, &shared.abort)?;
    warn_of_damage(res, &job.target);
    room_to_fetch(shared, res, &missing, &job.target)?;
    std::fs::create_dir_all(&job.target)
        .with_context(|| format!("creating {}", job.target.display()))?;
    for part in &missing {
        let file = partial(part.file_name);
        fetch_part(run, part, &file, done, progress)?;
        // Before it gets its name, and the manifest that vouches for it by its size.
        if let Err(e) = crate::fsx::sync_written(&file) {
            // Not kept for the next try: its sync can succeed without the lost bytes, and its hash reads
            // them from the memory.
            let _ = std::fs::remove_file(&file);
            return Err(e).with_context(|| format!("writing {} to the disk", file.display()));
        }
        done += part.size;
        progress(done, true);
    }
    // Again: somebody can have put a file there during a long download.
    refuse_not_ours(res, &job.target, &missing, &shared.abort)?;
    for part in &missing {
        let dest = job.target.join(part.file_name);
        crate::fsx::rename_waiting(&partial(part.file_name), &dest)
            .with_context(|| format!("renaming to {}", dest.display()))?;
        warn_of_class_file(res, &dest);
    }
    write_manifest(
        &manifest_path(res, &job.target),
        &Manifest {
            id: res.id.to_string(),
            version: job.version().to_string(),
            sha256: res.parts.iter().map(|p| p.sha256.to_string()).collect(),
            files: res.parts.iter().map(|p| p.file_name.to_string()).collect(),
        },
        &job.target,
    )
}

/// Say when the model `res`, just put at `file`, comes without class names and finds a class file of its
/// name there: it uses that one (`model::classes::resolve_class_names`).
fn warn_of_class_file(res: &Resource, file: &Path) {
    let yaml = file.with_extension("yaml");
    if res.kind == ResourceKind::Model && res.parts.len() == 1 && yaml.is_file() {
        tracing::warn!(
            "{}: {} was there before and is not from the catalog; the model uses the class names in \
             it. Rename or delete it if it belongs to another model",
            res.id,
            yaml.display()
        );
    }
}

/// A file that is not ours is where a model would go (not retried automatically). Holds
/// [`not_ours_text`].
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(super) struct NotOurs(String);

/// [`NotOurs`] when one of `parts` of the downloaded model `res` would replace a file that we did not put
/// there ([`not_ours_in_the_way`]). The weights of an export lie in a folder of ours: a damaged one is
/// replaced.
fn refuse_not_ours(
    res: &Resource,
    dir: &Path,
    parts: &[&crate::resources::catalog::Part],
    stop: &AtomicBool,
) -> Result<()> {
    if res.kind != ResourceKind::Model {
        return Ok(());
    }
    let files: Vec<&str> = parts.iter().map(|p| p.file_name).collect();
    match not_ours_in_the_way(res, dir, &files, stop)? {
        Some(why) => Err(anyhow!(NotOurs(why))),
        None => Ok(()),
    }
}

/// Room for the rest of the download of `missing` into `dir` ([`check_space`]).
fn room_to_fetch(
    shared: &Shared,
    res: &Resource,
    missing: &[&crate::resources::catalog::Part],
    dir: &Path,
) -> Result<()> {
    let needed = unfetched_bytes(missing.iter().copied(), dir);
    check_room(shared, res, dir, needed, (shared.opts.free_space)(dir))
}

/// [`check_space`] with how to start again: a command that failed is run again, with its own options
/// (`--dir`, `--file`); the service has its Download button.
fn check_room(
    shared: &Shared,
    res: &Resource,
    dir: &Path,
    needed: u64,
    free: Option<u64>,
) -> Result<()> {
    let advice = if shared.opts.retry {
        retry_advice(res)
    } else {
        "run the command again".to_string()
    };
    check_space(dir, needed, free, &advice)?;
    Ok(())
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
            let mut missing = Vec::new();
            for part in res.parts {
                let file = downloads.join(part.file_name);
                if std::fs::metadata(&file).is_ok_and(|m| m.len() == part.size) {
                    shared.set(job, State::Verifying);
                }
                if !file_matches(&file, part.size, part.sha256, &shared.abort)? {
                    missing.push(part);
                }
            }
            room_to_fetch(shared, res, &missing, &downloads)?;
            std::fs::create_dir_all(&downloads)
                .with_context(|| format!("creating {}", downloads.display()))?;
            let mut done = 0u64;
            for part in res.parts {
                let file = downloads.join(part.file_name);
                if missing.contains(&part) {
                    let partial = downloads.join(format!("{}.partial", part.file_name));
                    fetch_part(run, part, &partial, done, progress)?;
                    crate::fsx::rename_waiting(&partial, &file)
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
    let mut kinds = Vec::new();
    for (part, archive) in res.parts.iter().zip(&archives) {
        let kind = match &job.local_archives {
            Some(_) => archive_kind_of(archive).or(part.archive),
            None => part.archive,
        }
        .with_context(|| format!("{} is not an archive", archive.display()))?;
        kinds.push(kind);
    }
    let staging = sibling(&job.target, "staging")?;
    remove_any(&staging)?;
    // The target can be on another volume than the downloads. The size is only worked out when there
    // is something to compare it with.
    if let Some(free) = (shared.opts.free_space)(&staging) {
        let mut unpacked = 0u64;
        for ((part, archive), kind) in res.parts.iter().zip(&archives).zip(&kinds) {
            unpacked = unpacked.saturating_add(extract::unpacked_size(
                archive,
                *kind,
                part.layout,
                res.flavor(),
                target,
            )?);
        }
        check_room(shared, res, &job.target, unpacked, Some(free))?;
    }
    let result = (|| -> Result<BTreeSet<String>> {
        let mut got = BTreeSet::new();
        for ((part, archive), kind) in res.parts.iter().zip(&archives).zip(&kinds) {
            if shared.abort.load(Ordering::Relaxed) {
                bail!("cancelled before extracting {}", archive.display());
            }
            got.extend(extract::extract_part_until(
                archive,
                *kind,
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
        sync_staging(&staging, &job.target, &shared.abort)?;
        write_manifest(&staging.join(MANIFEST_FILE), &manifest, &staging)?;
        Ok(got)
    })();
    if let Err(e) = result {
        let _ = remove_any(&staging);
        return Err(e);
    }
    super::super::in_use::place(res, &staging, &job.target)?;
    if !local {
        for a in &archives {
            let keep = super::super::leftovers::keep_marker(a);
            if job.keep_downloads {
                // Kept on purpose: the cleanup leaves an archive with this marker alone.
                if let Err(e) = super::super::leftovers::write_keep_marker(&keep) {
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

/// [`sync_tree`] of the unpacked `staging` folder of `target`. A file that is gone or refused here was most
/// likely taken by a virus scanner.
pub(super) fn sync_staging(staging: &Path, target: &Path, stop: &AtomicBool) -> Result<()> {
    /// `ERROR_VIRUS_INFECTED` and `ERROR_VIRUS_DELETED`.
    const VIRUS: [i32; 2] = [225, 226];
    let taken = |io: &std::io::Error| {
        let gone = [ErrorKind::NotFound, ErrorKind::PermissionDenied].contains(&io.kind());
        gone || cfg!(windows) && io.raw_os_error().is_some_and(|c| VIRUS.contains(&c))
    };
    sync_tree(staging, stop).map_err(|e| {
        if !e.chain().filter_map(|c| c.downcast_ref()).any(taken) {
            return e;
        }
        e.context(format!(
            "an antivirus program may have removed a file: look at its log and exclude the folders {} \
             and {}",
            staging.display(),
            target.display()
        ))
    })
}

/// Every file in the staging folder `dir` to the disk, then the folders, the innermost first. Never for a
/// models folder, which holds gigabytes of the user's. Gives up before the next file once `stop` is set.
pub(super) fn sync_tree(dir: &Path, stop: &AtomicBool) -> Result<()> {
    for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let e = e?;
        let (kind, path) = (e.file_type()?, e.path());
        if stop.load(Ordering::Relaxed) {
            bail!("cancelled while writing {} to the disk", dir.display());
        }
        if kind.is_dir() {
            sync_tree(&path, stop)?;
        } else if kind.is_file() {
            crate::fsx::sync_written(&path)
                .with_context(|| format!("writing {} to the disk", path.display()))?;
        }
    }
    crate::fsx::sync_dir(dir);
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
/// through [`super::super::in_use::place`] first):
/// - `target` absent: one rename.
/// - `target` is a previous install of the same resource and nothing else
///   ([`super::super::exclusively_ours`]): rename it aside, rename staging in, delete the old one
///   (restored if the second rename fails).
/// - otherwise (a directory we do not own exclusively, e.g. a legacy flat `onnxruntime/` that
///   also holds per-flavor installs, a user `--dir` / `--dest`, or an install merged into one
///   earlier): merge file by file, first removing ONNX Runtime files of a previous install so
///   flavors never mix. The manifest it brings says so ([`super::super::mark_merged`]), so the directory
///   is never replaced as a whole later, even when its other files are gone (QA-025).
pub(in crate::resources::manager) fn put_in_place(
    res: &Resource,
    staging: &Path,
    target: &Path,
) -> Result<()> {
    let ort_windows = match res.kind {
        ResourceKind::OnnxRuntime(_) => Some(res.platform.is_some_and(|p| p.os == "windows")),
        _ => None,
    };
    put_files(res.id, ort_windows, staging, target)
}

/// [`put_in_place`] for resource `id`; `ort_windows` is Some for an ONNX Runtime install (whether
/// its file names are Windows ones).
pub(in crate::resources::manager) fn put_files(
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
        return move_in(staging, target).map_err(in_use_hint);
    }
    if super::super::exclusively_ours(target, id) {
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
    super::super::mark_merged(staging)?;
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
    // No wait: on Windows this refusal is how a loaded library is noticed.
    std::fs::rename(target, &old).map_err(in_use_hint)?;
    if let Err(e) = move_in(from, target) {
        let _ = crate::fsx::rename_waiting(&old, target);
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

/// Rename the finished folder `from` to `to`, on the disk before what it replaces (the previous install,
/// the archives) is deleted.
pub(in crate::resources::manager) fn move_in(from: &Path, to: &Path) -> std::io::Result<()> {
    crate::fsx::rename_waiting(from, to)?;
    if let Some(parent) = to.parent() {
        crate::fsx::sync_dir(parent);
    }
    Ok(())
}

fn merge_dir(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to).with_context(|| format!("creating {}", to.display()))?;
    let mut entries = std::fs::read_dir(from)
        .and_then(|rd| rd.collect::<std::io::Result<Vec<_>>>())
        .with_context(|| format!("reading {}", from.display()))?;
    // The manifest last: it vouches for the others.
    entries.sort_by_key(|e| e.file_name() == MANIFEST_FILE);
    for e in entries {
        let src = e.path();
        let dst = to.join(e.file_name());
        let ty = e.file_type()?;
        if ty.is_dir() {
            merge_dir(&src, &dst)?;
        } else {
            if std::fs::symlink_metadata(&dst).is_ok() {
                remove_any(&dst)?;
            }
            if e.file_name() == MANIFEST_FILE {
                crate::fsx::sync_dir(to);
            }
            crate::fsx::rename_waiting(&src, &dst)
                .with_context(|| format!("moving {}", dst.display()))?;
        }
    }
    crate::fsx::sync_dir(to);
    Ok(())
}
