//! Tests of the sync before the publish ([`super`]): what is synced, in which order, and what an
//! export does when it fails or is stopped meanwhile.

use super::super::tests::{all_formats, classes, lb, put_reviewed, tree};
use super::super::{
    ClassFilter, ExportReport, ExportStep, SplitConfig, is_stopped, reviewed_frames_filtered, run,
    run_filtered_until, run_selected,
};
use super::*;
use crate::collect::labels::BoxState;
use crate::sync::LockExt as _;
use crate::test_dirs::TempDir;
use std::sync::Mutex;

/// What was synced under a test's folder, in order, and the file name whose sync fails there.
/// Process-wide, because the syncs run on several threads.
struct Watched {
    root: PathBuf,
    seen: Vec<PathBuf>,
    fail: Option<(&'static str, io::ErrorKind)>,
}

static WATCHED: Mutex<Vec<Watched>> = Mutex::new(Vec::new());

/// Called at every sync of a file or folder.
pub(super) fn seen(path: &Path) -> io::Result<()> {
    let mut all = WATCHED.lock_recover();
    let Some(w) = all.iter_mut().find(|w| path.starts_with(&w.root)) else {
        return Ok(());
    };
    w.seen.push(path.to_path_buf());
    match w.fail {
        Some((name, kind)) if path.ends_with(name) => Err(kind.into()),
        _ => Ok(()),
    }
}

/// Watches the syncs under a folder until it is dropped.
struct Watch(PathBuf);

impl Watch {
    fn new(root: &Path, fail: Option<(&'static str, io::ErrorKind)>) -> Self {
        WATCHED.lock_recover().push(Watched {
            root: root.to_path_buf(),
            seen: Vec::new(),
            fail,
        });
        Self(root.to_path_buf())
    }

    fn seen(&self) -> Vec<PathBuf> {
        let all = WATCHED.lock_recover();
        let w = all.iter().find(|w| w.root == self.0).unwrap();
        w.seen.clone()
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        WATCHED.lock_recover().retain(|w| w.root != self.0);
    }
}

/// A dataset of two reviewed frames in `root`.
fn dataset(root: &Path) -> PathBuf {
    let dir = root.join("dataset");
    for stem in ["a", "b"] {
        let person = lb("person", [1.0, 1.0, 9.0, 9.0], BoxState::Accepted);
        put_reviewed(&dir, "drive", "2026-10-21", stem, vec![person], false);
    }
    dir
}

/// D9: an export was renamed into place without a sync, so a power cut could leave it under its
/// name with empty files.
#[test]
fn an_export_is_on_the_disk_before_it_takes_its_place() {
    let root = TempDir::new("export-sync");
    let dir = dataset(&root);
    let (fresh, chosen) = (root.join("exports/fresh"), root.join("chosen"));
    std::fs::create_dir_all(&chosen).unwrap();
    for out in [&fresh, &chosen] {
        let watch = Watch::new(out.parent().unwrap(), None);
        run(&dir, &classes(), &all_formats(out.clone())).unwrap();
        let seen = watch.seen();
        drop(watch);
        // Where each was when it was synced: in the hidden folder, or in place.
        let in_build = |p: &Path| p.to_string_lossy().contains(".building-");
        let at = |rel: &str| {
            let at = seen.iter().position(|p| in_build(p) && p.ends_with(rel));
            at.unwrap_or_else(|| panic!("{rel} was not synced before the publish: {seen:?}"))
        };
        for rel in tree(out) {
            if rel.ends_with(".jpg") {
                assert!(
                    !seen.iter().any(|p| p.ends_with(&rel)),
                    "{rel} is the dataset's own file"
                );
                continue;
            }
            // Then the folders it is in.
            let mut last = at(&rel);
            let mut up = Path::new(&rel).parent();
            while let Some(d) = up.filter(|d| !d.as_os_str().is_empty()) {
                let folder = at(&d.to_string_lossy());
                assert!(folder > last, "{rel}, then {}", d.display());
                last = folder;
                up = d.parent();
            }
        }
        // A folder that holds images only.
        at("images/train");
        // Last the folder the export appeared in.
        let appeared = if out == &fresh {
            fresh.parent().unwrap()
        } else {
            chosen.as_path()
        };
        assert_eq!(seen.last().map(PathBuf::as_path), Some(appeared));
        // An existing folder also before the files that make it look like an export move in.
        let times = seen.iter().filter(|p| *p == appeared).count();
        assert_eq!(times, if out == &fresh { 1 } else { 2 });
    }
}

/// A copied image (another disk) is the export's own file; a hard-linked one is not to be opened.
#[test]
fn only_files_of_the_exports_own_are_synced() {
    let root = TempDir::new("export-sync-own");
    let build = root.join("build");
    std::fs::create_dir_all(build.join("images/val")).unwrap();
    std::fs::write(root.join("frame.jpg"), b"x").unwrap();
    std::fs::hard_link(root.join("frame.jpg"), build.join("images/linked.jpg")).unwrap();
    std::fs::copy(root.join("frame.jpg"), build.join("images/copied.jpg")).unwrap();
    let (files, dirs) = listed(&build).unwrap();
    assert_eq!(files, [build.join("images/copied.jpg")]);
    assert_eq!(
        dirs,
        [
            build.clone(),
            build.join("images"),
            build.join("images/val")
        ]
    );
    // A copy keeps the mode of an image nobody may write, and exports all the same.
    let copied = build.join("images/copied.jpg");
    let mut mode = std::fs::metadata(&copied).unwrap().permissions();
    let before = mode.clone();
    mode.set_readonly(true);
    std::fs::set_permissions(&copied, mode).unwrap();
    sync_tree(&build, &|| false).unwrap();
    std::fs::set_permissions(&copied, before).unwrap();
}

/// A disk that turns out to be full, or fails, only when the bytes are written out fails the export;
/// a file system that cannot sync does not.
#[test]
fn a_failed_sync_fails_the_export_and_a_missing_one_does_not() {
    let root = TempDir::new("export-sync-fail");
    let dir = dataset(&root);
    let export = |name: &str, kind| {
        let out = root.join("exports").join(name);
        let _watch = Watch::new(&root.join("exports"), Some(("data.yaml", kind)));
        run(&dir, &classes(), &all_formats(out))
    };
    let e = format!(
        "{:#}",
        export("full", io::ErrorKind::StorageFull).unwrap_err()
    );
    assert!(e.contains("data.yaml") && e.contains("to the disk"), "{e}");
    assert_eq!(tree(&root.join("exports")), Vec::<String>::new());
    assert!(!root.join("exports/full").exists());
    let r: ExportReport = export("share", io::ErrorKind::Unsupported).unwrap();
    assert!(r.out_dir.join("data.yaml").is_file());
}

/// The dataset check exports each fold into a folder it throws away: a sync would only cost time.
#[test]
fn an_export_of_selected_frames_is_not_synced() {
    let root = TempDir::new("export-sync-fold");
    let dir = dataset(&root);
    let all = ClassFilter::default();
    let selected = reviewed_frames_filtered(&dir, &classes(), &SplitConfig::default(), &all);
    let watch = Watch::new(&root.join("folds"), None);
    let req = all_formats(root.join("folds/fold1"));
    let r = run_selected(&dir, &classes(), &req, &all, selected).unwrap();
    assert!(r.out_dir.join("data.yaml").is_file());
    assert_eq!(watch.seen(), Vec::<PathBuf>::new());
}

/// What a file system without a sync answers, by each system's number; a full disk and a failed
/// write are no such answer.
#[test]
fn a_file_system_without_a_sync_is_told_by_its_error() {
    let cannot = |code| cannot_sync(&io::Error::from_raw_os_error(code));
    let (missing, failed): (&[i32], &[i32]) = if cfg!(windows) {
        (&[1, 50], &[5, 112, 1117])
    } else if cfg!(target_os = "macos") {
        // ENOTSUP, EOPNOTSUPP, EINVAL; EIO, EACCES, ENOSPC, EDQUOT.
        (&[45, 102, 22], &[5, 13, 28, 69])
    } else {
        // EOPNOTSUPP (ENOTSUP is the same number), ENOSYS, EINVAL; as above.
        (&[95, 38, 22], &[5, 13, 28, 122])
    };
    for code in missing {
        assert!(cannot(*code), "{code}");
    }
    for code in failed {
        assert!(!cannot(*code), "{code}");
    }
}

#[test]
fn a_stop_during_the_sync_leaves_nothing() {
    let root = TempDir::new("export-sync-stop");
    let dir = dataset(&root);
    let publishing = AtomicBool::new(false);
    let e = run_filtered_until(
        &dir,
        &classes(),
        &all_formats(root.join("exports/new")),
        &ClassFilter::default(),
        &|s| {
            if s == ExportStep::Publishing {
                publishing.store(true, Ordering::SeqCst);
            }
        },
        &|| publishing.load(Ordering::SeqCst),
    )
    .unwrap_err();
    assert!(is_stopped(&e), "{e:#}");
    assert_eq!(tree(&root.join("exports")), Vec::<String>::new());
}
