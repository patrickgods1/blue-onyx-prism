//! Tests of the staging ([`super`]): the folder an export becomes, its publish, and what a crash, a
//! panic or a failed move leaves.

use super::super::tests::names_in;
use super::super::write_file;
use super::*;

#[test]
fn out_folder_new_empty_nonempty_or_dataset() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let dir = root.join("dataset");
    std::fs::create_dir_all(dir.join("day")).unwrap();
    let now = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000);
    // New and empty folders are used as they are.
    let new = root.join("new");
    assert_eq!(prepare_out(&dir, &new, now).unwrap(), new);
    assert!(
        !new.exists(),
        "nothing is created before the export is whole"
    );
    std::fs::create_dir_all(&new).unwrap();
    assert_eq!(prepare_out(&dir, &new, now).unwrap(), new);
    // A non-empty one gets a new export-<frame stamp> folder inside it.
    std::fs::write(new.join("x.txt"), b"x").unwrap();
    let sub = prepare_out(&dir, &new, now).unwrap();
    assert_eq!(sub.parent(), Some(new.as_path()));
    let name = sub.file_name().unwrap().to_string_lossy().into_owned();
    let stamp = name.strip_prefix("export-").expect("export- prefix");
    let parsed = crate::clock::parse_frame_stamp(stamp).expect("a frame stamp");
    let want: chrono::DateTime<chrono::Utc> = now.into();
    assert_eq!(parsed.timestamp(), want.timestamp());
    std::fs::create_dir_all(&sub).unwrap();
    assert!(
        prepare_out(&dir, &new, now).is_err(),
        "that folder exists now"
    );
    // The dataset, a folder inside it (existing or not) and a `..` path into it are refused.
    for out in [
        dir.clone(),
        dir.join("day"),
        dir.join("exports/a"),
        root.join("new/../dataset"),
    ] {
        let e = prepare_out(&dir, &out, now).unwrap_err().to_string();
        assert!(e.contains("dataset folder under review"), "{e}");
    }
    // The dataset's parent is fine (non-empty, so a subfolder).
    assert!(prepare_out(&dir, &root, now).unwrap().starts_with(&root));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_scratch_folder_left_by_a_crash_does_not_look_like_an_export() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let s = Staging::new(&root.join("exports/new")).unwrap();
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    // What `training::discover_exports` looks for, one level under exports/.
    for entry in names_in(&root.join("exports")) {
        let p = root.join("exports").join(entry);
        assert!(!p.join("classes.txt").exists() && !p.join("data.yaml").exists());
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_failed_final_move_keeps_the_finished_export_and_says_where() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let target = root.join("exports/new");
    let s = Staging::new(&target).unwrap();
    write_file(&s.build.join("export.json"), b"{}").unwrap();
    // Something else took the name meanwhile.
    write_file(&target.join("x.txt"), b"x").unwrap();
    let e = format!("{:#}", s.publish().unwrap_err());
    assert!(e.contains("complete in"), "{e}");
    assert!(e.contains(&*s.build.to_string_lossy()), "{e}");
    assert!(e.contains(&*target.to_string_lossy()), "{e}");
    assert!(s.build.join("export.json").is_file(), "kept");
    assert!(target.join("x.txt").is_file(), "what was there stays");
    let _ = std::fs::remove_dir_all(&root);
}

/// A scanner holding a new file open (no delete sharing) refuses the folder's rename with
/// "Access is denied" for a moment; the publish waits it out instead of failing the job.
#[cfg(windows)]
#[test]
fn a_folder_held_open_for_a_moment_is_still_published() {
    use std::os::windows::fs::OpenOptionsExt;
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let target = root.join("exports/new");
    let s = Staging::new(&target).unwrap();
    write_file(&s.build.join("export.json"), b"{}").unwrap();
    let held = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(s.build.join("export.json"))
        .unwrap();
    let refused = std::fs::rename(&s.build, &target).unwrap_err();
    assert!(crate::fsx::is_sharing_violation(&refused), "{refused:?}");
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(600));
        drop(held);
    });
    s.publish().unwrap();
    release.join().unwrap();
    assert!(target.join("export.json").is_file());
    assert!(!s.scratch.exists(), "the scratch folder is gone");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn files_of_an_export_move_up_with_what_marks_it_valid_last() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let s = Staging::new(&root).unwrap();
    for f in ["export.json", "classes.txt", "ignore.json", "data.yaml"] {
        write_file(&s.build.join(f), b"x").unwrap();
    }
    // The move stops at a file that cannot arrive: a folder holds its name.
    std::fs::create_dir_all(root.join("data.yaml/full")).unwrap();
    s.publish().unwrap_err();
    assert!(root.join("ignore.json").is_file(), "first");
    assert!(!root.join("export.json").exists(), "last");
    let _ = std::fs::remove_dir_all(&root);
}

/// Audit 2026-11 phase 2 (RA-055, RA-060): the scratch folder is held busy (marker beside it)
/// and recorded while the export runs; a publish, a discard and a panic each leave neither
/// marker nor record; a failed publish keeps the complete export with no marker (ended, never
/// swept); a scratch folder that cannot be removed keeps its marker, unlocked, for the sweep.
#[test]
fn the_scratch_folder_is_held_while_building_and_released_when_dealt_with() {
    use crate::storage::busy::{self, State};
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let pending = root
        .join("training")
        .join(crate::storage::sweep::EXPORTS_PENDING_DIR);
    let records = || names_in_or_none(&pending);
    // A new target: published.
    let s = Staging::recorded(&root.join("exports/new"), Some(&pending)).unwrap();
    assert!(busy::marker_of(&s.scratch).is_file());
    assert!(
        matches!(busy::probe(&s.scratch), State::Live),
        "held while building"
    );
    assert_eq!(records().len(), 1);
    let rec = pending.join(&records()[0]);
    assert_eq!(
        std::fs::read_to_string(&rec).unwrap(),
        std::path::absolute(&s.scratch)
            .unwrap()
            .display()
            .to_string()
    );
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    s.publish().unwrap();
    assert!(!busy::marker_of(&s.scratch).exists() && !s.scratch.exists());
    assert_eq!(records(), Vec::<String>::new());
    assert_eq!(names_in(&root.join("exports")), ["new"]);
    // An existing folder: discarded.
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let s = Staging::recorded(&chosen, Some(&pending)).unwrap();
    assert!(busy::marker_of(&s.scratch).starts_with(&chosen));
    s.discard();
    assert_eq!(names_in(&chosen), Vec::<String>::new());
    assert_eq!(records(), Vec::<String>::new());
    // A panic while building: dropped unsettled while unwinding.
    let target = root.join("exports/panicked");
    let r = std::panic::catch_unwind(|| {
        let s = Staging::recorded(&target, Some(&pending)).unwrap();
        write_file(&s.build.join("a.txt"), b"x").unwrap();
        panic!("a bug while building");
    });
    assert!(r.is_err());
    assert_eq!(names_in(&root.join("exports")), ["new"]);
    assert_eq!(records(), Vec::<String>::new());
    // A failed publish keeps the export, which then reads as ended (never swept).
    let target = root.join("exports/taken");
    let s = Staging::recorded(&target, Some(&pending)).unwrap();
    write_file(&s.build.join("classes.txt"), b"person\n").unwrap();
    write_file(&target.join("x.txt"), b"x").unwrap();
    s.publish().unwrap_err();
    assert!(s.build.join("classes.txt").is_file());
    assert!(!busy::marker_of(&s.scratch).exists());
    assert!(matches!(busy::probe(&s.scratch), State::Ended));
    assert_eq!(records(), Vec::<String>::new());
    drop(s);
    assert!(target.parent().unwrap().is_dir());
    // A scratch folder that cannot be removed: its marker stays, unlocked (a crash to the sweep).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let s = Staging::recorded(&root.join("exports/stuck"), Some(&pending)).unwrap();
        let sub = s.build.join("images");
        write_file(&sub.join("a.jpg"), b"x").unwrap();
        std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o555)).unwrap();
        if std::fs::write(sub.join("probe"), b"x").is_err() {
            s.discard();
            assert!(s.scratch.is_dir());
            let State::Crashed(claim) = busy::probe(&s.scratch) else {
                panic!("a scratch folder its export could not remove reads as crashed")
            };
            drop(claim);
            assert_eq!(records().len(), 1, "the record stays for the sweep");
        } else {
            eprintln!("skipped: permissions are not enforced for this user");
            s.discard();
        }
        let _ = std::fs::set_permissions(&sub, std::fs::Permissions::from_mode(0o755));
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The names in `dir`, none when it does not exist.
fn names_in_or_none(dir: &Path) -> Vec<String> {
    if dir.exists() {
        names_in(dir)
    } else {
        Vec::new()
    }
}

/// An export cut off by a crash: what the next storage sweep finds of it and removes,
/// beside a new target under exports/ and inside a folder of the user's choice.
#[test]
fn a_crashed_exports_scratch_is_what_the_storage_sweep_removes() {
    let root = std::env::temp_dir().join(format!("bop-export-{}", uuid::Uuid::new_v4()));
    let mut c = crate::config::Config {
        download_dir: Some(root.clone()),
        cache_dir: String::new(),
        ..Default::default()
    };
    c.models.clear();
    let settings = crate::storage::sweep::Settings::for_config(&c);
    let training = settings.training_dir();
    let pending = training.join(crate::storage::sweep::EXPORTS_PENDING_DIR);
    let chosen = root.join("chosen");
    std::fs::create_dir_all(&chosen).unwrap();
    let mut scratch = Vec::new();
    for target in [training.join("exports/20261123-1200"), chosen.clone()] {
        let s = Staging::recorded(&target, Some(&pending)).unwrap();
        write_file(&s.build.join("images/a.jpg"), b"x").unwrap();
        // A crash: the process is gone, so its lock is, while marker and folder stay.
        let busy = s.busy.borrow_mut().take().unwrap();
        busy.abandon();
        s.settled.set(true);
        scratch.push(s.scratch.clone());
    }
    let mut out = Vec::new();
    crate::storage::sweep::sweep_export_scratch(&settings, std::time::SystemTime::now(), &mut out);
    assert_eq!(out.len(), 2, "{out:?}");
    for p in &scratch {
        assert!(!p.exists(), "{}", p.display());
        assert!(!crate::storage::busy::marker_of(p).exists());
    }
    assert_eq!(names_in(&chosen), Vec::<String>::new());
    assert_eq!(names_in_or_none(&pending), Vec::<String>::new());
    let _ = std::fs::remove_dir_all(&root);
}
