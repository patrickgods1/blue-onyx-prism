//! Tests of the dataset walk and its day cache ([`super`]): what is taken from the cache, what is
//! read again, what a held label lock leaves, and when a frame without its sidecar still counts as
//! collected.

use super::super::tests::{
    S1, Tmp, dataset_frame, hand_placed, hold, index_ids, real_sidecar, review,
};
use super::*;
use std::time::Instant;

/// Late enough after everything the test just wrote that its days may be cached ([`DayStamp`]).
fn later() -> SystemTime {
    SystemTime::now() + Duration::from_secs(10)
}

/// The index line tells a collected frame that lost its sidecar from an image of the user's.
#[test]
fn a_lost_sidecar_counts_as_collected_only_while_the_index_says_so() {
    use crate::collect::layout::INDEX_FILE;
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    let day = p.join(rel);
    for stem in ["a", "b", "c"] {
        dataset_frame(p, rel, stem, 100, 200);
    }
    std::fs::remove_file(day.join("a.json")).unwrap();
    let u = dataset_usage(p);
    assert_eq!((u.prunable_bytes, u.hand_placed_frames), (500, 0));
    assert_eq!(prune_dataset(p, 0, 400).unwrap().deleted, 1);
    assert!(!day.join("a.jpg").exists() || !day.join("b.jpg").exists());

    // Its line damaged: nothing says it was collected, so it stays.
    let d = Tmp::new();
    let p = d.path();
    let day = p.join(rel);
    dataset_frame(p, rel, "a", 100, 200);
    std::fs::remove_file(day.join("a.json")).unwrap();
    std::fs::write(day.join(INDEX_FILE), b"{\"id\": \"a\", \n").unwrap();
    assert_eq!(prune_dataset(p, 90, 1).unwrap().deleted, 0);
    assert!(day.join("a.jpg").exists());

    // An index that cannot be read at all (a folder in its place): the same, and the day is
    // read again at the next walk instead of taken from the cache.
    std::fs::remove_file(day.join(INDEX_FILE)).unwrap();
    std::fs::create_dir(day.join(INDEX_FILE)).unwrap();
    let mut cache = DayCache::default();
    for _ in 0..2 {
        let r = prune_dataset_at(p, 90, 1, &|| false, &mut cache, later()).unwrap();
        assert_eq!((r.deleted, r.usage.hand_placed_frames), (0, 1), "{r:?}");
    }
    assert!(day.join("a.jpg").exists());
    assert_eq!(cache.days_walked(), 2);
}

/// Boxes that only got another spelling of their class do not keep a frame once rules rejected them
/// all; a box still pending, one of another class and a person's verdict each do.
#[test]
fn a_frame_of_respelled_boxes_goes_unless_a_person_worked_on_it() {
    use crate::collect::labels::{self, BoxState, LabelBox, LabelFile, Source, bulk, spots};
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    let day = p.join(rel);
    let motorcycle = |was: &str, state: BoxState, reason: Option<&str>| LabelBox {
        source: Source::Model,
        model_label: Some(was.into()),
        state,
        reason: reason.map(str::to_string),
        ..labels::tests_support::auto_box("motorcycle")
    };
    let by_rules = [
        (BoxState::Rejected, bulk::LOW_SCORE_REASON),
        (BoxState::Rejected, bulk::OTHER_CLASS_REASON),
        (BoxState::Rejected, bulk::SIZE_FLOOR_REASON),
        (BoxState::Accepted, spots::PARKED_REASON),
    ]
    .map(|(state, reason)| motorcycle("motorbike", state, Some(reason)));
    let kept = [
        ("pending", motorcycle("motorbike", BoxState::Pending, None)),
        (
            "other_class",
            motorcycle("bicycle", BoxState::Rejected, Some(bulk::LOW_SCORE_REASON)),
        ),
        (
            "accepted",
            motorcycle("motorbike", BoxState::Accepted, None),
        ),
        (
            "rejected",
            motorcycle("motorbike", BoxState::Rejected, None),
        ),
    ];
    let put = |stem: &str, more: Option<&LabelBox>| {
        dataset_frame(p, rel, stem, 100, 200);
        let f = LabelFile {
            boxes: by_rules.iter().chain(more).cloned().collect(),
            ..LabelFile::default()
        };
        labels::write(&day.join(format!("{stem}.labels.json")), &f).unwrap();
    };
    put("by_rules", None);
    for (stem, b) in &kept {
        put(stem, Some(b));
    }
    let r = prune_dataset(p, 90, 0).unwrap();
    let there = |stem: &str| {
        ["jpg", "json", "labels.json"].map(|e| day.join(format!("{stem}.{e}")).exists())
    };
    assert_eq!(there("by_rules"), [false; 3]);
    for (stem, _) in &kept {
        assert_eq!(there(stem), [true; 3], "{stem}");
    }
    assert_eq!((r.deleted, r.usage.protected_frames), (1, 4), "{r:?}");
}

/// The day cache answers as a fresh walk does: a frame seen between its image and its sidecar
/// is not kept as someone's own once the rest of it is in.
#[test]
fn the_day_cache_agrees_with_a_fresh_walk_on_hand_placed_images() {
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    let day = p.join(rel);
    hand_placed(p, rel, "own.jpg", 300, 10);
    dataset_frame(p, rel, "a", 100, 10);
    // Being written: the image is in, the sidecar is not.
    hand_placed(p, rel, &format!("{S1}.jpg"), 100, 0);
    // Walked long enough after its last change to be kept in the cache.
    let mut cache = DayCache::default();
    let walk = |cache: &mut DayCache| walk_dataset(p, later(), true, &|| false, cache).usage;
    let first = walk(&mut cache);
    assert_eq!((first.hand_placed_frames, first.prunable_bytes), (2, 200));
    assert_eq!(walk(&mut cache), first);
    assert_eq!(cache.days_walked(), 1, "the second walk was the cache's");
    // File times are coarse (the Windows clock tick is about 15 ms, Linux one tick): step past them.
    let step = || std::thread::sleep(Duration::from_millis(50));
    step();
    let sidecar = real_sidecar(&day, S1);
    let now = walk(&mut cache);
    assert_eq!(
        (now.hand_placed_frames, now.prunable_bytes),
        (1, 300 + sidecar)
    );
    assert_eq!(now, dataset_usage(p));
    // The protected frames are counted as before, an image of one's own with them.
    step();
    crate::collect::labels::write(
        &day.join("own.labels.json"),
        &crate::collect::labels::LabelFile {
            status: crate::collect::labels::Status::Reviewed,
            ..Default::default()
        },
    )
    .unwrap();
    let now = walk(&mut cache);
    assert_eq!((now.hand_placed_frames, now.protected_frames), (0, 1));
    assert_eq!(now, dataset_usage(p));
}

/// RA-105: a walk takes the day folders that look unchanged from its cache, and reads again a
/// day that changed (a review renames a label file into it) or lost frames to a prune.
#[test]
fn a_walk_reads_again_only_the_days_that_changed() {
    let d = Tmp::new();
    let p = d.path();
    let (day1, day2) = (p.join("ir/cam/2026-01-01"), p.join("ir/cam/2026-01-02"));
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 5);
    dataset_frame(p, "ir/cam/2026-01-01", "b", 100, 5);
    dataset_frame(p, "ir/cam/2026-01-02", "c", 100, 4);
    let mut cache = DayCache::default();
    let w = walk_dataset(p, later(), true, &|| false, &mut cache);
    assert_eq!(
        (cache.days_walked(), cache.len(), w.entries.len()),
        (2, 2, 3)
    );
    let w = walk_dataset(p, later(), true, &|| false, &mut cache);
    assert_eq!(
        (cache.days_walked(), w.entries.len(), w.usage.prunable_bytes),
        (2, 3, 600),
        "nothing changed: nothing read"
    );
    // File times are coarse (the Windows clock tick is about 15 ms, Linux one tick): step past them.
    std::thread::sleep(Duration::from_millis(50));
    review(&day1, "a");
    let w = walk_dataset(p, later(), true, &|| false, &mut cache);
    assert_eq!(
        cache.days_walked(),
        3,
        "only the reviewed day is read again"
    );
    assert_eq!((w.entries.len(), w.usage.protected_frames), (2, 1));
    // A walk as of now: the day changed within the racy window is read and not kept.
    let before = cache.days_walked();
    let w = walk_dataset(p, SystemTime::now(), true, &|| false, &mut cache);
    assert!(cache.days_walked() > before);
    assert_eq!(w.usage.protected_frames, 1);
    // A prune drops the day it deletes from; the other day stays cached.
    walk_dataset(p, later(), true, &|| false, &mut cache);
    let before = cache.days_walked();
    let r = prune_dataset_at(p, 0, 250, &|| false, &mut cache, later()).unwrap();
    assert_eq!(
        cache.days_walked(),
        before,
        "the pass's walk came from the cache"
    );
    assert_eq!(r.deleted, 1);
    assert!(!day1.join("b.jpg").exists() && day2.join("c.jpg").is_file());
    assert!(r.oldest_prunable.is_some(), "c is left");
    assert!(!cache.days.contains_key(&day1) && cache.days.contains_key(&day2));
    std::thread::sleep(Duration::from_millis(50));
    let w = walk_dataset(p, later(), true, &|| false, &mut cache);
    assert_eq!(cache.days_walked(), before + 1);
    assert_eq!(w.entries.len(), 1);
}

/// RA-105: a cache that missed a review (a file system whose folder times do not move) costs
/// no reviewed frame: each frame's label file is read again right before it goes.
#[test]
fn a_stale_day_cache_never_costs_a_reviewed_frame() {
    let d = Tmp::new();
    let p = d.path();
    let day = p.join("ir/cam/2026-01-01");
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 5);
    dataset_frame(p, "ir/cam/2026-01-01", "b", 100, 4);
    let mut cache = DayCache::default();
    walk_dataset(p, later(), true, &|| false, &mut cache);
    review(&day, "a");
    // The cache believes the day unchanged.
    let key = DayStamp::of(&day, later()).settled().unwrap();
    cache.days.get_mut(&day).unwrap().0 = key;
    let walked = cache.days_walked();
    let r = prune_dataset_at(p, 0, 1, &|| false, &mut cache, later()).unwrap();
    assert_eq!(cache.days_walked(), walked, "the stale entry was used");
    assert!(day.join("a.jpg").is_file(), "the reviewed frame stays");
    assert!(!day.join("b.jpg").exists());
    assert_eq!((r.deleted, r.usage.protected_frames), (1, 1));
    assert_eq!(r.oldest_prunable, None);
}

/// The cleaning walk removes nothing either while the label lock is held, but counts on: the
/// collector goes by the report's figures until the next pass, which then cleans that day even
/// when nothing changed in it.
#[test]
fn a_held_label_lock_in_the_walk_removes_nothing_and_counts_on() {
    let d = Tmp::new();
    let p = d.path();
    let (day1, day2) = (p.join("ir/cam/2026-01-01"), p.join("ir/cam/2026-01-02"));
    let machine = crate::collect::labels::LabelFile::default();
    for (day, rel) in [(&day1, "ir/cam/2026-01-01"), (&day2, "ir/cam/2026-01-02")] {
        dataset_frame(p, rel, "a", 100, 200);
        crate::collect::labels::write(&day.join("orphan.labels.json"), &machine).unwrap();
        real_sidecar(day, S1);
    }
    // A day out of step: its image is gone, its line is not.
    let day3 = p.join("ir/cam/2026-01-03");
    dataset_frame(p, "ir/cam/2026-01-03", "x", 100, 1);
    std::fs::remove_file(day3.join("x.jpg")).unwrap();
    let mut cache = DayCache::default();
    let pass = |cache: &mut DayCache| prune_dataset_at(p, 90, 1, &|| false, cache, later());
    let held = hold(p, ".labels.lock");
    // One short wait, not one for each leftover. A pass may wait behind another test too, but not
    // every one.
    let one_wait = || {
        let started = Instant::now();
        pass(&mut DayCache::default()).unwrap();
        started.elapsed() < 3 * crate::collect::labels::DELETE_LOCK_WAIT
    };
    assert!((0..20).any(|_| one_wait()));
    let r = pass(&mut cache).unwrap();
    assert_eq!((r.deleted, r.remaining, r.failed), (0, 2, 0), "{r:?}");
    assert_eq!((r.repaired_days, r.orphan_sidecars), (0, 0), "{r:?}");
    assert_eq!((r.busy, r.stopped), (Some(".labels.lock"), false));
    assert_eq!(r.usage, dataset_usage(p));
    assert_eq!(r.usage.prunable_bytes, 400);
    assert!(r.oldest_prunable.is_some());
    for day in [&day1, &day2] {
        for name in ["a.jpg", "orphan.labels.json", &format!("{S1}.json")] {
            assert!(day.join(name).is_file(), "{name} stays");
        }
    }
    assert_eq!(index_ids(&day3), ["x"]);
    drop(held);
    let r = pass(&mut cache).unwrap();
    assert_eq!((r.deleted, r.orphan_sidecars, r.repaired_days), (2, 2, 1));
    for day in [&day1, &day2] {
        assert!(!day.exists(), "{}", day.display());
    }
}

/// A day whose listing broke off is counted as far as it was read and read again at the next walk:
/// kept, its missing frames would stay out of the figures. It is not taken for one to repair either.
#[test]
fn a_day_not_listed_to_its_end_is_not_kept() {
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    for stem in ["a", "b", "c"] {
        dataset_frame(p, rel, stem, 100, 5);
    }
    let whole = dataset_usage(p);
    let mut cache = DayCache::default();
    for listed in [0, 1, 2] {
        let broken = crate::collect::layout::break_off(&p.join(rel), listed);
        let cut = walk_dataset(p, later(), true, &|| false, &mut cache);
        drop(broken);
        assert!(cut.incomplete, "{listed}");
        assert!(cut.usage.prunable_bytes < whole.prunable_bytes, "{listed}");
        assert!(cut.repair.is_empty(), "{listed}");
        assert!(cache.is_empty(), "{listed}: kept");
        let now = walk_dataset(p, later(), true, &|| false, &mut cache);
        assert_eq!((now.usage, now.incomplete), (whole, false), "{listed}");
        cache.clear();
    }
}

/// N103: "not found" alone does not say that a file is gone: a share that is away answers it for every
/// file. Only a day folder that is there without the file does.
#[test]
fn a_file_not_found_is_known_gone_only_beside_its_day_folder() {
    use std::io::{Error, ErrorKind};
    let d = Tmp::new();
    let day = d.path().join("ir/cam/2026-01-01");
    let file = day.join("a.json");
    let not_found = Error::from(ErrorKind::NotFound);
    assert!(not_known(&not_found, &file, &day), "the folder is away");
    std::fs::create_dir_all(&day).unwrap();
    assert!(!not_known(&not_found, &file, &day), "gone");
    assert!(not_known(&Error::from(ErrorKind::TimedOut), &file, &day));
    std::fs::write(&file, b"{}").unwrap();
    assert!(not_known(&not_found, &file, &day), "back since");
}

/// N103: an index that is not found but not gone either (a dangling link here, a share that dropped for
/// a moment): its frames look like someone's own, so the day is not kept and the figures are not whole.
#[cfg(unix)]
#[test]
fn a_day_whose_index_is_not_known_to_be_gone_is_not_kept() {
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    dataset_frame(p, rel, "a", 100, 200);
    let index = p.join(rel).join(crate::collect::layout::INDEX_FILE);
    std::fs::remove_file(&index).unwrap();
    std::os::unix::fs::symlink("away", &index).unwrap();
    let mut cache = DayCache::default();
    let mut incomplete = || {
        let w = walk_dataset(p, later(), true, &|| false, &mut cache);
        (w.incomplete, cache.len())
    };
    assert_eq!(incomplete(), (true, 0));
    std::fs::remove_file(&index).unwrap();
    assert_eq!(incomplete(), (false, 1), "no index at all");
}

/// N103: an image whose sidecar cannot be asked about (here its name is too long for the file system)
/// looks like someone's own, so the day is not kept and the figures are not whole.
#[cfg(unix)]
#[test]
fn a_day_with_a_sidecar_that_cannot_be_asked_about_is_not_kept() {
    let d = Tmp::new();
    let day = d.path().join("ir/cam/2026-01-01");
    std::fs::create_dir_all(&day).unwrap();
    // `.jpg` just fits in 255 bytes, `.json` does not.
    let image = day.join(format!("{}.jpg", "a".repeat(251)));
    std::fs::write(&image, b"x").unwrap();
    let mut cache = DayCache::default();
    let mut walk = || {
        let w = walk_dataset(d.path(), later(), false, &|| false, &mut cache);
        (w.incomplete, cache.len())
    };
    assert_eq!(walk(), (true, 0));
    std::fs::rename(&image, day.join("a.jpg")).unwrap();
    assert_eq!(walk(), (false, 1), "no sidecar at all");
}

/// N103: a day folder that lists its files and lets none be looked at gives no sizes, not sizes of 0.
#[cfg(unix)]
#[test]
fn a_day_whose_files_cannot_be_looked_at_is_not_kept() {
    use std::os::unix::fs::PermissionsExt as _;
    let d = Tmp::new();
    let rel = "ir/cam/2026-01-01";
    dataset_frame(d.path(), rel, "a", 100, 200);
    let day = d.path().join(rel);
    let mode = |m: u32| {
        std::fs::set_permissions(&day, std::fs::Permissions::from_mode(m)).unwrap();
    };
    let mut cache = DayCache::default();
    let mut walk = || {
        let w = walk_dataset(d.path(), later(), false, &|| false, &mut cache);
        (w.incomplete, cache.len())
    };
    mode(0o444);
    let open = std::fs::metadata(day.join("a.jpg")).is_ok();
    let locked = walk();
    mode(0o755);
    // For root every folder is open.
    if !open {
        assert_eq!(locked, (true, 0));
    }
    assert_eq!(walk(), (false, 1));
}

/// B5: the sizes are not read to the end either once the collector thread is asked to stop.
#[test]
fn a_survey_ends_at_a_stop() {
    let d = Tmp::new();
    dataset_frame(d.path(), "ir/cam/2026-01-01", "a", 100, 5);
    let mut cache = DayCache::default();
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    crate::collect::bind_stop(Some(stop));
    let stopped = dataset_survey(d.path(), &mut cache);
    crate::collect::bind_stop(None);
    assert_eq!((stopped, cache.days_walked()), (Survey::default(), 0));
    assert!(dataset_survey(d.path(), &mut cache).usage.prunable_bytes > 0);
}

/// A camera that could not be listed makes the figures incomplete, for a count and for a pass, and the
/// pass deletes nothing the whole figures would not have it delete.
#[test]
fn figures_without_a_camera_that_was_not_listed_say_so() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/gate/2026-01-01", "a", 100, 5);
    dataset_frame(p, "ir/yard/2026-01-01", "b", 100, 5);
    let whole = dataset_survey(p, &mut DayCache::default());
    assert!(!whole.incomplete);
    let broken = crate::collect::layout::break_off(&p.join("ir/yard"), 0);
    let part = dataset_survey(p, &mut DayCache::default());
    assert!(part.incomplete);
    assert!(part.usage.prunable_bytes < whole.usage.prunable_bytes);
    // Room for the frame it sees, not for both.
    let cap = part.usage.prunable_bytes;
    let pass = prune_dataset(p, 0, cap).unwrap();
    assert_eq!((pass.incomplete, pass.deleted), (true, 0));
    drop(broken);
    let pass = prune_dataset(p, 0, cap).unwrap();
    assert_eq!((pass.incomplete, pass.deleted), (false, 1));
}

/// No day at all where some were is not a whole answer, for as long as it lasts and whatever was
/// forgotten of the days; for a folder that never had one, or whose last frame a pass deleted, it is.
#[test]
fn a_folder_that_lists_no_day_any_more_is_not_whole() {
    let d = Tmp::new();
    let p = d.path();
    let mut cache = DayCache::default();
    let mut whole = |cap| {
        cache.clear();
        !prune_dataset_with(p, 0, cap, &|| false, &mut cache)
            .unwrap()
            .incomplete
    };
    assert!(whole(0), "a new folder");
    dataset_frame(p, "ir/gate/2026-01-01", "a", 100, 5);
    assert!(whole(0));
    std::fs::rename(p.join("ir"), p.join("away")).unwrap();
    assert!(!whole(0) && !whole(0));
    std::fs::rename(p.join("away"), p.join("ir")).unwrap();
    assert!(whole(1), "back, and deleted by this pass");
    assert!(!p.join("ir").exists());
    assert!(whole(1));
}
