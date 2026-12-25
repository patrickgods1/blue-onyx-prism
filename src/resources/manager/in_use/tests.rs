//! Tests of updates to runtimes in use ([`super`]): in-place and staged installs, and how a staged
//! one is applied or discarded.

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
