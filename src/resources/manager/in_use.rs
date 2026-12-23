//! Runtime directories in use (OpenVINO, an ONNX Runtime flavor, the CUDA libraries): an update is
//! never swapped in under a process that has the runtime loaded.
//!
//! A process that loads a runtime from one of our installs first calls [`before_load`], which
//! takes a shared lock on `<parent>/.<name>.in-use` and keeps it for the life of the process (the
//! OS drops it when the process exits). The download manager replaces an installed version only
//! while it can take that lock exclusively ([`place`]); otherwise the new version is kept, complete
//! and with its manifest, as `<parent>/.<name>.pending`, and the next process that loads the
//! runtime swaps it in before loading ([`before_load`]): an update of a loaded runtime is used
//! after a restart. The service also applies the catalog's version when it plans a generation, for
//! every runtime, also one the config does not load ([`waits_for_next_start`], [`apply_pending`]).
//! What waits for an install that is gone, or is of an older pin, is left as it is (shown with its
//! size on the Resources card, where Remove deletes it). A swap that a crash cut between its two
//! renames is put back before a load ([`before_load`], `super::leftovers`).
//!
//! Why not swap in place: on Windows the directory of a loaded DLL cannot be renamed, so the swap
//! failed and was retried for the whole backoff series; on Unix the rename works, but libraries a
//! runtime loads later (OpenVINO device plugins, ONNX Runtime providers, cuDNN sub-libraries)
//! would then come from the new version into a process running the old one. A process that does
//! not take part (an older release of this program) is caught by the failing rename on Windows,
//! which stages the update too.
//!
//! User-managed runtimes (`openvino_dir`, `onnxruntime_dir`) have no manifest of ours: they are
//! never swapped and get no lock file beside them. An install into a user's `--dir` / `--dest`
//! that held other files has our manifest, marked merged: it is locked and staged like any
//! install of ours, but its update is merged in file by file, never swapped (QA-025,
//! [`super::exclusively_ours`]).
//!
//! Spawned children: on Unix the lock belongs to the open file, and a child that another thread
//! is spawning holds a copy of every descriptor from its fork until its exec (close-on-exec acts
//! only then), so closing the lock file alone can leave the lock held for that moment. An
//! [`ExclusiveUse`] therefore unlocks when dropped, so neither this process's own shared lock
//! right after it nor another process's waits on it. The shared locks are held for the life of
//! the process; a process that exits while one of its threads is spawning can keep its lock for
//! that moment, and a load that starts within it applies a staged update at the next start
//! instead, so [`before_load`] does not retry the exclusive lock.

use super::worker::{put_files, put_in_place, remove_any};
use super::*;
use std::fs::{File, TryLockError};

/// Suffix of the lock file beside a runtime directory.
const IN_USE: &str = "in-use";
/// Suffix of a downloaded update waiting for the next start.
const PENDING: &str = "pending";
/// How long [`before_load`] waits for an install that holds the exclusive lock (a swap takes
/// seconds) before loading anyway.
const SHARED_WAIT: Duration = Duration::from_secs(30);

/// `<parent>/.<name>.pending`: the downloaded update of the runtime in `target` that waits for
/// the next start.
pub fn pending_dir(target: &Path) -> Option<PathBuf> {
    staged_sibling(target, PENDING)
}

pub(super) fn lock_path(target: &Path) -> Option<PathBuf> {
    staged_sibling(target, IN_USE)
}

/// `<parent>/.<name>.<what>` beside `target` (nothing is created).
fn staged_sibling(target: &Path, what: &str) -> Option<PathBuf> {
    let name = target.file_name()?.to_string_lossy();
    Some(
        target
            .parent()
            .unwrap_or(Path::new("."))
            .join(format!(".{name}.{what}")),
    )
}

/// The version of resource `id` staged for `target` ([`pending_dir`]): its manifest names `id`
/// and every file it lists is there.
pub fn staged_version(id: &str, target: &Path) -> Option<String> {
    let pending = pending_dir(target)?;
    let path = pending.join(MANIFEST_FILE);
    read_manifest(&path)
        .filter(|m| m.id == id && install_damage(&path, &pending).is_none())
        .map(|m| m.version)
}

/// `res`, in this version, is downloaded for `target`, but only a later start puts it in place: the
/// copy there, an older version or what is left of a damaged one, is in use. Not when the copy there
/// is whole: what lies beside it then is left from an earlier update.
pub(crate) fn waits_for_next_start(res: &Resource, target: &Path) -> bool {
    staged_version(res.id, target).is_some_and(|v| v == res.version)
        && read_manifest(&target.join(MANIFEST_FILE)).is_some_and(|m| m.id == res.id)
        && !is_installed(res, target)
}

/// What a person has to do so that a downloaded copy that waits ([`waits_for_next_start`]) is put in
/// place, for every text that says so. An elevated server never does that itself ([`before_load`]).
pub(crate) fn next_start() -> &'static str {
    if crate::backend::load_guard::checks_folders() {
        "start the service or the program once without administrator rights"
    } else {
        "restart the service or the program"
    }
}

/// What makes a copy downloaded to `target` the one that is used. When this process has loaded what is
/// in `target`, the copy is staged beside it ([`next_start`]); else any start of the service does (also
/// for an elevated command beside a service that is not).
pub(crate) fn to_use(target: &Path) -> &'static str {
    if loaded_here(target) {
        next_start()
    } else {
        "restart the service or the program"
    }
}

fn open_lock(target: &Path) -> std::io::Result<File> {
    let path = lock_path(target).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{} has no directory name", target.display()),
        )
    })?;
    crate::private_dir::nofollow::open_or_create(&path)
}

/// Exclusive use of a runtime directory: no process (this one included) has it loaded, and none
/// can load it until this is dropped.
pub(super) struct ExclusiveUse {
    file: File,
}

impl ExclusiveUse {
    /// None: some process has the runtime loaded.
    pub(super) fn try_take(target: &Path) -> std::io::Result<Option<Self>> {
        let file = open_lock(target)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { file })),
            Err(TryLockError::WouldBlock) => Ok(None),
            Err(TryLockError::Error(e)) => Err(e),
        }
    }
}

impl Drop for ExclusiveUse {
    /// Unlocked, not only closed: a child that another thread is spawning holds a copy of the
    /// descriptor until it execs, and on Unix the lock lasts until every copy is closed (see the
    /// module docs).
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

/// Where [`place`] put a finished install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Placed {
    /// At `target`, usable now.
    InPlace,
    /// In [`pending_dir`]: the runtime is loaded by a process; the next start swaps it in.
    Staged(PathBuf),
}

/// Move a finished `staging` directory of `res` to `target`, or stage it ([`Placed::Staged`]) when
/// `target` holds an install of ours (its manifest names `res`, also one merged into a user's
/// directory) that a process has loaded (see the module docs). Whether the directory is then
/// replaced as a whole or merged into is [`put_in_place`]'s rule, here and when the staged update
/// is applied.
pub(crate) fn place(res: &Resource, staging: &Path, target: &Path) -> Result<Placed> {
    let placed = put_or_stage(res, staging, target);
    // S1d: what was found for that folder no longer speaks for it, also when a merge failed halfway.
    crate::backend::load_guard::forget(target);
    placed
}

/// The work of [`place`].
fn put_or_stage(res: &Resource, staging: &Path, target: &Path) -> Result<Placed> {
    let ours = res.kind.is_runtime()
        && read_manifest(&target.join(MANIFEST_FILE)).is_some_and(|m| m.id == res.id);
    let Some(pending) = pending_dir(target).filter(|_| ours) else {
        put_in_place(res, staging, target)?;
        // A fresh install where the previous one is gone: an update staged beside that one is
        // superseded (nothing would swap it in over this version).
        if res.kind.is_runtime()
            && let Some(p) = pending_dir(target).filter(|p| p.exists())
            && let Err(e) = remove_any(&p)
        {
            tracing::warn!("{e:#}; Remove on the Resources card deletes it");
        }
        return Ok(Placed::InPlace);
    };
    let exclusive = ExclusiveUse::try_take(target);
    if let Err(e) = &exclusive {
        // No lock file possible (a read-only parent, another account's file): try the swap; a
        // loaded Windows runtime still fails the rename, which stages it below.
        tracing::debug!("{}: no in-use lock: {e}", target.display());
    }
    if !matches!(exclusive, Ok(None)) {
        match put_in_place(res, staging, target) {
            Ok(()) => {
                // An update staged earlier is superseded.
                if pending.exists() {
                    let _ = remove_any(&pending);
                }
                return Ok(Placed::InPlace);
            }
            Err(e) if staging.is_dir() && target.is_dir() => tracing::warn!(
                "{e:#}; keeping the new {} {} for the next start instead",
                res.title,
                res.version
            ),
            Err(e) => return Err(e),
        }
    }
    drop(exclusive);
    remove_any(&pending)?;
    std::fs::rename(staging, &pending)
        .with_context(|| format!("moving {} to {}", staging.display(), pending.display()))?;
    tracing::info!(
        "{} {} downloaded; {} is in use by a running process, so the new version replaces it the \
         next time Blue Onyx Prism starts ({} to use it now)",
        res.title,
        res.version,
        target.display(),
        to_use(target)
    );
    Ok(Placed::Staged(pending))
}

/// Shared locks this process holds, by runtime directory (kept for the life of the process).
static HELD: Mutex<Vec<(PathBuf, File)>> = Mutex::new(Vec::new());

/// This process loaded the runtime in `dir` (holds its shared lock, see [`before_load`]).
pub(super) fn loaded_here(dir: &Path) -> bool {
    HELD.lock_recover().iter().any(|(d, _)| d == dir)
}

/// Call right before this process loads a runtime from `dir` (idempotent per directory): when
/// `dir` is an install of ours, swap in a staged update while no other process has it loaded,
/// then mark it in use for the life of the process. Failures are logged; loading goes on.
///
/// S1d: a run whose folders are checked ([`crate::backend::load_guard::checks_folders`], an
/// elevated command) swaps nothing in and puts no set-aside install back: the folders above a
/// runtime may let others add a `.<name>.pending` or `.<name>.old-<pid>` after the preflight,
/// and a swap would delete the installed copy for it. Both wait for the next ordinary start.
pub fn before_load(dir: &Path) {
    let checked = crate::backend::load_guard::checks_folders();
    if !checked && std::fs::symlink_metadata(dir).is_err() {
        recover_missing_runtime(dir);
        // S1d: what was found for that folder no longer speaks for it.
        crate::backend::load_guard::forget(dir);
    }
    let Some(id) = read_manifest(&dir.join(MANIFEST_FILE)).map(|m| m.id) else {
        return;
    };
    let mut held = HELD.lock_recover();
    if held.iter().any(|(d, _)| d == dir) {
        return;
    }
    if checked {
        left_for_next_start(dir);
    } else {
        apply_if_staged(&id, dir);
        crate::backend::load_guard::forget(dir);
    }
    match shared_lock(dir) {
        Ok(Some(file)) => held.push((dir.to_path_buf(), file)),
        Ok(None) => tracing::warn!(
            "{} is still being replaced by another process after {} s; loading it anyway",
            dir.display(),
            SHARED_WAIT.as_secs()
        ),
        Err(e) => tracing::debug!("{}: no in-use lock: {e}", dir.display()),
    }
}

/// Before a generation is planned (`Provisioner::prepare`, RA resources-11), or before the load when
/// what is in `dir` lacks its library: swap in a staged update now, as [`before_load`] would, while no
/// process has it loaded. Nothing when this process loaded it already or it is no install of ours. True when applied.
pub(crate) fn apply_pending(dir: &Path) -> bool {
    let Some(id) = read_manifest(&dir.join(MANIFEST_FILE)).map(|m| m.id) else {
        return false;
    };
    if crate::backend::load_guard::checks_folders() {
        left_for_next_start(dir);
        return false;
    }
    let held = HELD.lock_recover();
    if held.iter().any(|(d, _)| d == dir) {
        return false;
    }
    let applied = apply_if_staged(&id, dir);
    if applied {
        crate::backend::load_guard::forget(dir);
    }
    applied
}

/// An elevated run leaves a staged update of `dir` where it is ([`before_load`]); said at each
/// ask (a load, a generation's prepare), at most a few times a run.
fn left_for_next_start(dir: &Path) {
    if pending_dir(dir).is_some_and(|p| p.is_dir()) {
        tracing::info!(
            "a downloaded update of {} waits beside it; this command runs as administrator or \
             root, so it uses the installed version and leaves the update to the next start of \
             the service or of a command run without those rights",
            dir.display()
        );
    }
}

/// Swap the staged update of `dir` in when there is one and no process has `dir` loaded (the
/// caller holds [`HELD`]). True when applied.
fn apply_if_staged(id: &str, dir: &Path) -> bool {
    let Some(pending) = pending_dir(dir).filter(|p| p.is_dir()) else {
        return false;
    };
    match ExclusiveUse::try_take(dir) {
        Ok(Some(_exclusive)) => apply_staged(id, &pending, dir),
        Ok(None) => {
            tracing::info!(
                "a downloaded update of {id} waits in {}, but another process has {} loaded; \
                 this process uses the installed version, and the update is applied at the first \
                 start after every process using it has stopped",
                pending.display(),
                dir.display()
            );
            false
        }
        Err(e) => {
            tracing::debug!("{}: no in-use lock: {e}", dir.display());
            false
        }
    }
}

/// `dir` is missing: when a crash cut a swap of it between its two renames, its set-aside install
/// (`.<name>.old-<pid>`, whose manifest names the resource and so its download root) is put back
/// ([`super::leftovers::recover_missing`]).
fn recover_missing_runtime(dir: &Path) {
    let (Some(parent), Some(name)) = (dir.parent(), dir.file_name().and_then(|n| n.to_str()))
    else {
        return;
    };
    let Ok(rd) = std::fs::read_dir(parent) else {
        return;
    };
    let root = rd.flatten().find_map(|e| {
        let n = e.file_name();
        let (stem, _) = super::leftovers::set_aside_name(n.to_str()?)?;
        let m = read_manifest(&e.path().join(MANIFEST_FILE))?;
        (stem == name)
            .then(|| super::leftovers::root_of(dir, &m.id))
            .flatten()
    });
    if let Some(root) = root {
        super::leftovers::recover_missing(&root, dir);
    }
}

/// A shared lock on `dir`'s lock file, waiting up to [`SHARED_WAIT`] for an install holding it
/// exclusively; None when it is still held.
fn shared_lock(dir: &Path) -> std::io::Result<Option<File>> {
    let file = open_lock(dir)?;
    let waited = crate::fsx::lock_wait_with(
        &file,
        crate::fsx::LockKind::Shared,
        crate::fsx::deadline_after(SHARED_WAIT),
        crate::fsx::Pauses::fixed(Duration::from_millis(100)),
        || true,
    )?;
    Ok((waited == crate::fsx::Waited::Held).then_some(file))
}

/// Put the staged update `pending` of resource `id` into `target` (the caller holds the
/// exclusive lock): swapped in when `target` is our install alone, else merged file by file
/// (`worker::put_files`, [`super::exclusively_ours`]). An incomplete one is deleted (the resolver
/// then plans the update again). True when it is in place.
fn apply_staged(id: &str, pending: &Path, target: &Path) -> bool {
    let path = pending.join(MANIFEST_FILE);
    let manifest = read_manifest(&path).filter(|m| m.id == id);
    let damage = manifest
        .as_ref()
        .map(|_| install_damage(&path, pending))
        .unwrap_or_else(|| Some(format!("no manifest of {id}")));
    let Some(m) = manifest.filter(|_| damage.is_none()) else {
        tracing::warn!(
            "discarding the downloaded update of {id} in {}: {}; it is downloaded again when \
             needed",
            pending.display(),
            damage.unwrap_or_default()
        );
        let _ = remove_any(pending);
        return false;
    };
    // The same rule as a direct install (QA-025): only an install that is ours alone is replaced
    // as a whole; one merged into a user's directory is merged again, the user's files kept.
    let platform = crate::resources::catalog::Platform::current();
    let ort_windows =
        crate::resources::catalog::find(id, platform.os, platform.arch).and_then(|r| {
            match r.kind {
                ResourceKind::OnnxRuntime(_) => Some(r.platform.is_some_and(|p| p.os == "windows")),
                _ => None,
            }
        });
    match put_files(id, ort_windows, pending, target) {
        Ok(()) => {
            tracing::info!(
                "installed the downloaded {id} {} into {} (it was staged while the previous \
                 version was in use)",
                m.version,
                target.display()
            );
            true
        }
        Err(e) => {
            tracing::warn!(
                "{e:#}; staying on the installed version, the update stays in {}",
                pending.display()
            );
            false
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// A scratch folder `bop-inuse-<tag>-<uuid>`, removed on drop (also when the test fails).
    fn tmp(tag: &str) -> crate::test_dirs::TempDir {
        crate::test_dirs::TempDir::new(&format!("inuse-{tag}"))
    }

    fn openvino() -> &'static Resource {
        let p = crate::resources::catalog::Platform::current();
        crate::resources::catalog::openvino_runtime(p.os, p.arch)
            .or_else(|| crate::resources::catalog::openvino_runtime("linux", "x86_64"))
            .unwrap()
    }

    /// A complete install of `id` at `version` in `dir` with one library file holding `content`.
    fn install(dir: &Path, id: &str, version: &str, content: &[u8]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("lib.bin"), content).unwrap();
        let m = Manifest {
            id: id.into(),
            version: version.into(),
            sha256: vec!["0".repeat(64)],
            files: vec!["lib.bin".into()],
        };
        super::super::write_manifest(&dir.join(MANIFEST_FILE), &m, dir).unwrap();
    }

    fn content(dir: &Path) -> Vec<u8> {
        std::fs::read(dir.join("lib.bin")).unwrap()
    }

    /// Nobody has the runtime loaded: the new version replaces the old one at once.
    #[test]
    fn an_unused_runtime_is_replaced_in_place() {
        let root = tmp("free");
        let res = openvino();
        let target = root.join("openvino");
        install(&target, res.id, "old", b"v1");
        let staging = root.join(".openvino.staging");
        install(&staging, res.id, res.version, b"v2");
        // A leftover of an older staged update is superseded.
        install(&pending_dir(&target).unwrap(), res.id, "older", b"v0");
        assert_eq!(place(res, &staging, &target).unwrap(), Placed::InPlace);
        assert_eq!(content(&target), b"v2");
        assert!(!pending_dir(&target).unwrap().exists());
        assert!(!staging.exists());
    }

    /// Another process has it loaded (its shared lock): the update waits beside it, the loaded
    /// files stay, and the first load after that process stopped swaps it in.
    #[test]
    fn a_loaded_runtime_is_staged_and_applied_at_the_next_load() {
        let root = tmp("busy");
        let res = openvino();
        let target = root.join("openvino");
        install(&target, res.id, "old", b"v1");
        let other = open_lock(&target).unwrap();
        other.lock_shared().unwrap();

        let staging = root.join(".openvino.staging");
        install(&staging, res.id, res.version, b"v2");
        let pending = pending_dir(&target).unwrap();
        assert_eq!(
            place(res, &staging, &target).unwrap(),
            Placed::Staged(pending.clone())
        );
        assert_eq!(content(&target), b"v1", "the loaded files are untouched");
        assert_eq!(
            staged_version(res.id, &target).as_deref(),
            Some(res.version)
        );
        assert_eq!(staged_version("onnxruntime-cpu", &target), None);

        // Still loaded elsewhere: this process loads the installed version.
        let probe = root.join("probe");
        install(&probe, res.id, "old", b"p1");
        install(&pending_dir(&probe).unwrap(), res.id, res.version, b"p2");
        let holder = open_lock(&probe).unwrap();
        holder.lock_shared().unwrap();
        before_load(&probe);
        assert_eq!(content(&probe), b"p1");
        drop(holder);

        // The other process stopped: the next load applies the update first. Unlocked before the
        // close: other tests spawn processes, and a child forked by another thread holds a copy
        // of `other` until it execs, which a close alone leaves locked (the module docs).
        other.unlock().unwrap();
        drop(other);
        before_load(&target);
        assert_eq!(content(&target), b"v2");
        assert!(!pending.exists());
        assert_eq!(staged_version(res.id, &target), None);
        let m = read_manifest(&target.join(MANIFEST_FILE)).unwrap();
        assert_eq!(m.version, res.version);

        // Now this process holds it: a further update is staged again.
        let staging = root.join(".openvino.staging");
        install(&staging, res.id, "newer", b"v3");
        assert_eq!(
            place(res, &staging, &target).unwrap(),
            Placed::Staged(pending.clone())
        );
        assert_eq!(content(&target), b"v2");
    }

    /// QA-025: an install of ours merged into a user's folder (other files beside it) that a
    /// process had loaded is staged like any install of ours, and the next load merges the
    /// update in: the user's files stay. The same holds for a folder whose manifest says merged
    /// and nothing else.
    #[test]
    fn a_staged_update_of_a_merged_install_keeps_the_users_files() {
        let root = crate::test_dirs::TempDir::new("inuse-merged");
        let res = openvino();
        let target = root.join("shared");
        install(&target, res.id, "old", b"v1");
        std::fs::write(target.join("keep.txt"), b"mine").unwrap();
        let other = open_lock(&target).unwrap();
        other.lock_shared().unwrap();
        let staging = root.join(".shared.staging");
        install(&staging, res.id, res.version, b"v2");
        let pending = pending_dir(&target).unwrap();
        assert_eq!(
            place(res, &staging, &target).unwrap(),
            Placed::Staged(pending.clone())
        );
        other.unlock().unwrap();
        drop(other);
        before_load(&target);
        assert_eq!(content(&target), b"v2");
        assert_eq!(std::fs::read(target.join("keep.txt")).unwrap(), b"mine");
        assert!(!pending.exists());
        assert!(super::super::is_merged(&target.join(MANIFEST_FILE)));

        // Merged earlier, nothing else there: still merged, not swapped (a swap would drop the
        // file the merge left that the new version does not list).
        let dir = root.join("flagged");
        install(&dir, res.id, "old", b"v1");
        std::fs::write(dir.join("old-only.bin"), b"from v1").unwrap();
        let m = Manifest {
            id: res.id.into(),
            version: "old".into(),
            sha256: Vec::new(),
            files: vec!["lib.bin".into(), "old-only.bin".into()],
        };
        super::super::write_manifest_as(&dir.join(MANIFEST_FILE), &m, &dir, true).unwrap();
        install(&pending_dir(&dir).unwrap(), res.id, res.version, b"v2");
        assert!(apply_pending(&dir));
        assert_eq!(content(&dir), b"v2");
        assert!(dir.join("old-only.bin").is_file());
    }

    /// A staged update that lost a file is discarded, not swapped in.
    #[test]
    fn a_damaged_staged_update_is_discarded() {
        let root = tmp("damaged");
        let res = openvino();
        let target = root.join("openvino");
        install(&target, res.id, "old", b"v1");
        let pending = pending_dir(&target).unwrap();
        install(&pending, res.id, res.version, b"v2");
        std::fs::remove_file(pending.join("lib.bin")).unwrap();
        assert_eq!(staged_version(res.id, &target), None);
        before_load(&target);
        assert_eq!(content(&target), b"v1");
        assert!(!pending.exists());
    }

    /// A user-managed runtime (no manifest of ours) is never swapped and gets no lock file.
    #[test]
    fn a_user_managed_runtime_is_left_alone() {
        let root = tmp("user");
        let dir = root.join("openvino");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("lib.bin"), b"mine").unwrap();
        let pending = pending_dir(&dir).unwrap();
        install(&pending, openvino().id, "x", b"v2");
        before_load(&dir);
        assert_eq!(content(&dir), b"mine");
        assert!(pending.exists());
        assert!(!lock_path(&dir).unwrap().exists());
    }

    /// RA resources-11: an install into a folder that is gone (deleted by hand) supersedes the
    /// update staged beside it, which nothing would ever swap in.
    #[test]
    fn a_fresh_install_supersedes_a_pending_without_its_install() {
        let root = tmp("fresh-pending");
        let res = openvino();
        let target = root.join("openvino");
        let pending = pending_dir(&target).unwrap();
        install(&pending, res.id, "older", b"v0");
        let staging = root.join(".openvino.staging");
        install(&staging, res.id, res.version, b"v1");
        assert_eq!(place(res, &staging, &target).unwrap(), Placed::InPlace);
        assert_eq!(content(&target), b"v1");
        assert!(!pending.exists());
    }

    /// RA resources-11: `apply_pending` (a generation about to load the runtime) swaps a staged
    /// update in when no process has the runtime loaded, and leaves it while one has.
    #[test]
    fn apply_pending_swaps_in_only_while_nobody_loads_it() {
        let root = tmp("apply");
        let res = openvino();
        let target = root.join("openvino");
        install(&target, res.id, "old", b"v1");
        let pending = pending_dir(&target).unwrap();
        install(&pending, res.id, res.version, b"v2");
        let other = open_lock(&target).unwrap();
        other.lock_shared().unwrap();
        assert!(!apply_pending(&target));
        assert_eq!(content(&target), b"v1");
        other.unlock().unwrap();
        drop(other);
        assert!(apply_pending(&target));
        assert_eq!(content(&target), b"v2");
        assert!(!pending.exists());
        assert!(!apply_pending(&target), "nothing staged any more");
    }

    /// A copy of another version than the catalog's, left by an older release, says nothing.
    #[test]
    fn only_the_catalogs_version_waits_for_the_next_start() {
        let root = tmp("waits");
        let res = openvino();
        let target = root.join("openvino");
        let pending = pending_dir(&target).unwrap();
        install(&pending, res.id, res.version, b"v2");
        assert!(!waits_for_next_start(res, &target), "nothing to replace");
        install(&target, res.id, "old", b"v1");
        assert!(waits_for_next_start(res, &target));
        std::fs::remove_file(target.join("lib.bin")).unwrap();
        assert!(waits_for_next_start(res, &target), "a damaged one");
        install(&pending, res.id, "older", b"v0");
        assert!(!waits_for_next_start(res, &target));
        install(&pending, res.id, res.version, b"v2");
        install(&target, res.id, res.version, b"v2");
        assert!(!waits_for_next_start(res, &target), "whole");
    }

    /// RA resources-10: a runtime missing after a swap that a crash cut between its renames is
    /// put back by the next load.
    #[test]
    fn before_load_restores_a_runtime_cut_mid_swap() {
        let root = tmp("cut");
        let res = openvino();
        let target = root.join(res.dest);
        let parent = target.parent().unwrap();
        let name = target.file_name().unwrap().to_str().unwrap();
        install(
            &parent.join(format!(".{name}.old-4242")),
            res.id,
            "1",
            b"v1",
        );
        before_load(&target);
        assert_eq!(content(&target), b"v1");
        assert!(!parent.join(format!(".{name}.old-4242")).exists());
    }

    /// S1d fix 2: an elevated run swaps no staged update in and puts no set-aside install back
    /// (either may have been planted after its preflight); an ordinary run does both.
    #[test]
    fn an_elevated_run_leaves_staged_and_set_aside_installs() {
        use crate::backend::load_guard::{Class, Elevation, with_test_policy};
        let root = tmp("elevated");
        let res = openvino();
        let target = root.join("openvino");
        install(&target, res.id, "old", b"v1");
        let pending = pending_dir(&target).unwrap();
        install(&pending, res.id, res.version, b"v2");
        let missing = root.join("cut").join(res.dest);
        let parent = missing.parent().unwrap();
        let name = missing.file_name().unwrap().to_str().unwrap();
        let set_aside = parent.join(format!(".{name}.old-4242"));
        install(&set_aside, res.id, "1", b"v1");
        let elevated = |f: &dyn Fn()| {
            with_test_policy(
                "blue-onyx-prism list-devices",
                Class::LoadsRuntime,
                Elevation::Administrator,
                f,
            )
        };
        elevated(&|| {
            assert!(!apply_pending(&target));
            before_load(&missing);
        });
        assert_eq!(content(&target), b"v1");
        assert!(pending.is_dir());
        assert!(set_aside.is_dir() && !missing.exists());
        // A load (which then holds the folder for this process: its own folder).
        let loaded = root.join("loaded").join("openvino");
        install(&loaded, res.id, "old", b"v1");
        let loaded_pending = pending_dir(&loaded).unwrap();
        install(&loaded_pending, res.id, res.version, b"v2");
        elevated(&|| before_load(&loaded));
        assert_eq!(content(&loaded), b"v1");
        assert!(loaded_pending.is_dir());
        // The same folders in an ordinary run.
        assert!(apply_pending(&target));
        assert_eq!(content(&target), b"v2");
        before_load(&missing);
        assert_eq!(content(&missing), b"v1");
    }

    /// An elevated run asks once per folder. What it found does not speak for the install that was put
    /// there since: over an older one, or where there was none.
    #[test]
    fn an_install_put_in_place_is_judged_again() {
        use crate::backend::load_guard::{
            Class, Depth, Elevation, Use, admit, tests as guard, with_test_policy,
        };
        let root = tmp("judged");
        let res = openvino();
        for fresh in [false, true] {
            let target = root.join(if fresh { "fresh" } else { "ours" });
            install(&target, res.id, "old", b"v1");
            if fresh {
                std::fs::remove_file(target.join(MANIFEST_FILE)).unwrap();
            }
            let staging = root.join("staging");
            install(&staging, res.id, res.version, b"v2");
            if !guard::private_here(&target, Depth::Tree) || !guard::open_up(&staging) {
                return;
            }
            let command = "blue-onyx-prism";
            with_test_policy(
                command,
                Class::LoadsRuntime,
                Elevation::Administrator,
                || {
                    let ask = || admit(Use::Runtime, "OpenVINO", Some((&target, Depth::Tree)));
                    ask().unwrap();
                    if fresh {
                        std::fs::remove_dir_all(&target).unwrap();
                    }
                    assert_eq!(place(res, &staging, &target).unwrap(), Placed::InPlace);
                    assert!(ask().unwrap_err().contains("refused"));
                },
            );
        }
    }

    /// Plain files (models) and a fresh install are placed directly.
    #[test]
    fn a_fresh_runtime_install_needs_no_lock() {
        let root = tmp("fresh");
        let res = openvino();
        let target = root.join("openvino");
        let staging = root.join(".openvino.staging");
        install(&staging, res.id, res.version, b"v1");
        assert_eq!(place(res, &staging, &target).unwrap(), Placed::InPlace);
        assert_eq!(content(&target), b"v1");
        assert!(!lock_path(&target).unwrap().exists());
    }
}
