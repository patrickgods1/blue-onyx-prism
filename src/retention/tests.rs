//! Tests of the retention ([`super`]): the planner, the saved-image folder's limits, what a dataset
//! prune deletes and keeps, the sweeper's stop, `join_within` and the free space of a disk.

use super::*;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

/// A fresh temp directory removed on drop.
pub(super) struct Tmp(PathBuf);
impl Tmp {
    pub(super) fn new() -> Self {
        let p = std::env::temp_dir().join(format!("bop-ret-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    pub(super) fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) fn at(secs: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(secs)
}
pub(super) fn e(name: &str, t: u64, size: u64) -> (PathBuf, SystemTime, u64) {
    (PathBuf::from(name), at(t), size)
}
fn paths(v: Vec<&(PathBuf, SystemTime, u64)>) -> Vec<PathBuf> {
    v.into_iter().map(|e| e.0.clone()).collect()
}

#[test]
fn constants() {
    assert_eq!(MIN_FREE_MB, 1024);
    assert_eq!(SWEEP_INTERVAL, Duration::from_secs(600));
    assert_eq!(FIRST_SWEEP_DELAY, Duration::from_secs(30));
    assert_eq!(FREE_SPACE_WARN_INTERVAL, Duration::from_secs(3600));
}

#[test]
fn unlimited_deletes_nothing() {
    let v = [e("a", 1, 10), e("b", 2, 10)];
    assert!(plan_prune(&v, at(1_000_000), None, None).is_empty());
}

#[test]
fn deletes_by_age_oldest_first() {
    let v = [e("new", 900, 1), e("old2", 20, 1), e("old1", 10, 1)];
    let out = paths(plan_prune(
        &v,
        at(1000),
        Some(Duration::from_secs(500)),
        None,
    ));
    assert_eq!(out, vec![PathBuf::from("old1"), PathBuf::from("old2")]);
}

#[test]
fn deletes_by_size_until_under_cap() {
    let v = [e("c", 3, 40), e("a", 1, 40), e("b", 2, 40)];
    let out = paths(plan_prune(&v, at(10), None, Some(80)));
    assert_eq!(out, vec![PathBuf::from("a")]);
    let out = paths(plan_prune(&v, at(10), None, Some(30)));
    assert_eq!(
        out,
        vec![PathBuf::from("a"), PathBuf::from("b"), PathBuf::from("c")]
    );
    assert!(plan_prune(&v, at(10), None, Some(120)).is_empty());
}

#[test]
fn age_then_size_and_future_mtime_kept() {
    let v = [
        e("old", 1, 100),
        e("a", 900, 50),
        e("b", 950, 50),
        e("future", 5000, 50),
    ];
    let out = paths(plan_prune(
        &v,
        at(1000),
        Some(Duration::from_secs(500)),
        Some(100),
    ));
    // "old" by age; then 150 bytes remain, the cap 100 drops the oldest kept ("a").
    assert_eq!(out, vec![PathBuf::from("old"), PathBuf::from("a")]);
}

/// `name` in `dir`, `bytes` long, modified `age_secs` ago.
fn file_aged(dir: &Path, name: &str, bytes: usize, age_secs: u64) {
    let p = dir.join(name);
    std::fs::write(&p, vec![0u8; bytes]).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&p)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(age_secs))
        .unwrap();
}

#[test]
fn prune_only_touches_images_directly_in_dir() {
    let d = Tmp::new();
    let p = d.path();
    const MB: usize = 1024 * 1024;
    // Three saved images (oldest first), one with its reference copy.
    file_aged(p, "a_od.jpg", MB, 300);
    file_aged(p, "a.jpg", MB, 300);
    file_aged(p, "b_od.jpg", MB, 200);
    file_aged(p, "c_od.jpg", MB, 100);
    for n in ["keep.txt", "keep.json"] {
        std::fs::write(p.join(n), vec![0u8; MB]).unwrap();
    }
    std::fs::create_dir(p.join("sub")).unwrap();
    std::fs::write(p.join("sub/x_od.jpg"), b"x").unwrap();
    // Everything is brand new: the age limit deletes nothing.
    let r = prune_saved_images(p, 1, 0, &CancellationToken::new()).unwrap();
    assert_eq!(r.deleted, 0);
    assert_eq!((r.remaining, r.remaining_bytes), (3, 4 * MB as u64));
    // Size cap of 1 MB leaves the newest image; the oldest goes with its reference; text
    // files and the subfolder stay.
    let r = prune_saved_images(p, 0, 1, &CancellationToken::new()).unwrap();
    assert_eq!(r.deleted, 2);
    assert_eq!(r.freed_bytes, 3 * MB as u64);
    assert_eq!((r.remaining, r.remaining_bytes), (1, MB as u64));
    assert!(p.join("keep.txt").exists() && p.join("keep.json").exists());
    assert!(p.join("sub/x_od.jpg").exists());
    assert!(!p.join("a.jpg").exists() && !p.join("a_od.jpg").exists());
    assert!(p.join("c_od.jpg").exists());
}

/// S1: the pruner deletes only what the writer wrote (`<stem>_od.jpg`, and `<stem>.jpg` when
/// its `<stem>_od.jpg` is there); a jpg or png the user put in the folder stays, whatever its
/// age and the size cap.
#[test]
fn prune_keeps_foreign_images() {
    let d = Tmp::new();
    let p = d.path();
    const DAY: u64 = 24 * 60 * 60;
    for n in [
        "holiday.jpg",
        "scan.png",
        "photo.JPEG",
        "x_OD.JPG",
        "cam.jpg.bak",
    ] {
        file_aged(p, n, 4096, 90 * DAY);
    }
    file_aged(p, "cam1_od.jpg", 4096, 90 * DAY);
    file_aged(p, "cam1.jpg", 4096, 90 * DAY);
    // An upload named `y_od.jpg`: the writer made `y_od_od.jpg` and `y_od.jpg`.
    file_aged(p, "y_od_od.jpg", 4096, 90 * DAY);
    file_aged(p, "y_od.jpg", 4096, 90 * DAY);
    file_aged(p, "new_od.jpg", 4096, 0);
    let r = prune_saved_images(p, 30, 1, &CancellationToken::new()).unwrap();
    assert_eq!(r.deleted, 2, "{r:?}");
    let mut left: Vec<String> = std::fs::read_dir(p)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(
        left,
        [
            "cam.jpg.bak",
            "holiday.jpg",
            "new_od.jpg",
            "photo.JPEG",
            "scan.png",
            "x_OD.JPG"
        ]
    );
}

#[cfg(unix)]
#[test]
fn prune_ignores_symlinks() {
    let d = Tmp::new();
    let outside = Tmp::new();
    std::fs::write(outside.path().join("t.jpg"), vec![0u8; 2 * 1024 * 1024]).unwrap();
    std::os::unix::fs::symlink(outside.path().join("t.jpg"), d.path().join("l_od.jpg")).unwrap();
    let r = prune_saved_images(d.path(), 0, 1, &CancellationToken::new()).unwrap();
    assert_eq!(r.deleted, 0);
    assert!(outside.path().join("t.jpg").exists());
    assert!(d.path().join("l_od.jpg").symlink_metadata().is_ok());
}

/// A frame (`<stem>.jpg` + `.json` + its index line) in `<dir>/<rel_day>`, `age_days` old.
pub(super) fn dataset_frame(dir: &Path, rel_day: &str, stem: &str, size: usize, age_days: u64) {
    let day = dir.join(rel_day);
    std::fs::create_dir_all(&day).unwrap();
    let t = SystemTime::now() - Duration::from_secs(age_days * SECS_PER_DAY);
    for ext in ["jpg", "json"] {
        let p = day.join(format!("{stem}.{ext}"));
        std::fs::write(&p, vec![0u8; size]).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&p)
            .unwrap()
            .set_modified(t)
            .unwrap();
    }
    let line = crate::collect::record::IndexLine {
        id: stem.into(),
        timestamp: "t".into(),
        scene: "ir".into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: vec![crate::collect::Bucket::Empty],
        labels: Vec::new(),
        bytes: 2 * size as u64,
    };
    crate::collect::layout::append_line(
        &day.join(crate::collect::layout::INDEX_FILE),
        &serde_json::to_string(&line).unwrap(),
    )
    .unwrap();
}

#[test]
fn dataset_prune_keeps_human_work_and_deletes_machine_labels_with_their_frame() {
    use crate::collect::labels::{self, LabelFile, Status};
    let d = Tmp::new();
    let p = d.path();
    let day = p.join("ir/cam/2026-01-01");
    let put = |stem: &str, f: Option<LabelFile>| {
        dataset_frame(p, "ir/cam/2026-01-01", stem, 100, 200);
        if let Some(f) = f {
            labels::write(&day.join(format!("{stem}.labels.json")), &f).unwrap();
        }
    };
    put(
        "reviewed",
        Some(LabelFile {
            status: Status::Reviewed,
            ..LabelFile::default()
        }),
    );
    put(
        "sent_back",
        Some(LabelFile {
            reviewed_at: Some("2026-01-02T00:00:00.000Z".into()),
            ..LabelFile::default()
        }),
    );
    // An auto-label run that found nothing.
    put("auto_empty", Some(LabelFile::default()));
    put("plain", None);
    dataset_frame(p, "ir/cam/2026-01-01", "garbled", 100, 200);
    std::fs::write(day.join("garbled.labels.json"), b"not json").unwrap();

    let u = dataset_usage(p);
    assert_eq!(
        (u.prunable_bytes, u.protected_bytes, u.protected_frames),
        (400, 600, 3)
    );
    let r = prune_dataset(p, 90, 1).unwrap();
    assert_eq!((r.deleted, r.remaining, r.failed), (2, 0, 0));
    assert_eq!(
        r.usage,
        DatasetUsage {
            protected_bytes: 600,
            protected_frames: 3,
            ..DatasetUsage::default()
        }
    );
    for f in [
        "reviewed.jpg",
        "reviewed.json",
        "reviewed.labels.json",
        "sent_back.jpg",
        "garbled.jpg",
    ] {
        assert!(day.join(f).exists(), "{f}");
    }
    for f in [
        "auto_empty.jpg",
        "auto_empty.json",
        "auto_empty.labels.json",
        "plain.jpg",
    ] {
        assert!(!day.join(f).exists(), "{f}");
    }
}

#[test]
fn dataset_cap_counts_only_what_it_can_delete() {
    use crate::collect::labels::{self, LabelFile, Status};
    let d = Tmp::new();
    let p = d.path();
    let day = p.join("ir/cam/2026-01-01");
    for (stem, age) in [("a", 3), ("b", 2), ("c", 1)] {
        dataset_frame(p, "ir/cam/2026-01-01", stem, 100, age);
    }
    // Protected "a" is the oldest and bigger than the cap: it takes no room from b and c.
    let reviewed = LabelFile {
        status: Status::Reviewed,
        ..LabelFile::default()
    };
    labels::write(&day.join("a.labels.json"), &reviewed).unwrap();
    let r = prune_dataset(p, 0, 400).unwrap();
    assert_eq!(r.deleted, 0);
    assert_eq!(r.usage.prunable_bytes, 400);
    // A second pass at the same cap has nothing to do: the figure is at the cap, not over it.
    assert_eq!(prune_dataset(p, 0, 400).unwrap().deleted, 0);
}

/// The sidecar the collector writes beside the frame `stem` of `day`, two days old; its size.
pub(super) fn real_sidecar(day: &Path, stem: &str) -> u64 {
    let mut r = crate::collect::record::empty_record();
    r.id = stem.into();
    let p = day.join(format!("{stem}.json"));
    std::fs::write(&p, serde_json::to_vec(&r).unwrap()).unwrap();
    age(&p, 24 * TWO_HOURS);
    p.metadata().unwrap().len()
}

/// An image someone put into the day folder `rel_day`: no sidecar, no index line.
pub(super) fn hand_placed(
    dir: &Path,
    rel_day: &str,
    name: &str,
    size: usize,
    age_days: u64,
) -> PathBuf {
    let day = dir.join(rel_day);
    std::fs::create_dir_all(&day).unwrap();
    file_aged(&day, name, size, age_days * SECS_PER_DAY);
    day.join(name)
}

/// 0.3.1 audit D2: only what the collector or an import wrote goes to the caps. An image
/// without a sidecar and without an index line is the user's own.
#[test]
fn a_prune_never_deletes_an_image_someone_put_into_a_day_folder() {
    use crate::collect::labels::{self, LabelFile};
    let d = Tmp::new();
    let p = d.path();
    let day = "ir/cam/2026-01-01";
    let mine = hand_placed(p, day, "holiday.jpg", 5000, 400);
    // An auto-label run over the folder leaves a label file beside it.
    let labels_of_mine = labels::path_of_frame(&mine);
    labels::write(&labels_of_mine, &LabelFile::default()).unwrap();
    // A folder with nothing but such an image.
    let alone = hand_placed(p, "day/own/2026-01-02", "a.jpg", 700, 400);
    for (stem, age) in [("old", 300), ("mid", 5), ("new", 1)] {
        dataset_frame(p, day, stem, 100, age);
    }

    let u = dataset_usage(p);
    assert_eq!((u.prunable_bytes, u.protected_frames), (600, 0));
    assert_eq!((u.hand_placed_bytes, u.hand_placed_frames), (5700, 2));
    // Over the age limit: only the collected frame goes.
    let r = prune_dataset(p, 90, 0).unwrap();
    assert_eq!((r.deleted, r.remaining), (1, 2), "{r:?}");
    assert!(!p.join(day).join("old.jpg").exists());
    // Over the size limit: the collected frames, oldest first, until they fit.
    let r = prune_dataset(p, 0, 200).unwrap();
    assert_eq!((r.deleted, r.usage.prunable_bytes), (1, 200), "{r:?}");
    assert_eq!(r.usage.hand_placed_frames, 2);
    assert!(!p.join(day).join("mid.jpg").exists());
    assert!(p.join(day).join("new.jpg").exists());
    for f in [&mine, &labels_of_mine, &alone] {
        assert!(f.exists(), "{}", f.display());
    }
    // Nothing but such images left over the limit: nothing to delete, and nothing to repair
    // at every pass.
    prune_dataset(p, 0, 1).unwrap();
    for _ in 0..2 {
        let r = prune_dataset(p, 90, 1).unwrap();
        assert_eq!((r.deleted, r.failed, r.repaired_days), (0, 0, 0), "{r:?}");
        assert_eq!(r.usage.prunable_bytes, 0);
        assert_eq!(r.oldest_prunable, None);
    }
    assert!(mine.exists() && alone.exists());
}

/// Review round 1 of D2: LabelMe writes `<image>.json` beside an image, so a `.json` alone does
/// not make it a collected frame: its stem must be a frame's, or the index must list it.
#[test]
fn an_image_with_a_labelme_file_beside_it_is_never_deleted() {
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    let mine = hand_placed(p, rel, "mine.jpg", 5000, 400);
    let labelme = mine.with_extension("json");
    std::fs::write(&labelme, br#"{"version": "5.4.1", "shapes": []}"#).unwrap();
    // A frame's name, and in the place of its sidecar no file: a folder.
    let named = hand_placed(p, rel, &format!("{S1}.jpg"), 300, 400);
    std::fs::create_dir(named.with_extension("json")).unwrap();
    // Review round 2: a frame's name, and beside it what LabelMe writes, another frame's sidecar,
    // a sidecar cut short, and a PNG's LabelMe file (no `.jpg` at all).
    let texts = [
        br#"{"version": "5.4.1", "flags": {}, "shapes": [], "imagePath": "x.jpg"}"#.to_vec(),
        serde_json::to_vec(&crate::collect::record::empty_record()).unwrap(),
        br#"{"version": 1, "id": "2026"#.to_vec(),
    ];
    let mut more = Vec::new();
    for (i, text) in texts.iter().enumerate() {
        let stem = format!("2026010{}T000000000Z_mine", i + 2);
        let jpg = hand_placed(p, "day/yard/2026-01-01", &format!("{stem}.jpg"), 50, 400);
        std::fs::write(jpg.with_extension("json"), text).unwrap();
        age(&jpg.with_extension("json"), 24 * TWO_HOURS);
        more.extend([jpg.with_extension("json"), jpg]);
    }
    let png = hand_placed(p, "day/yard/2026-01-01", &format!("{S3}.png"), 50, 400);
    std::fs::write(png.with_extension("json"), &texts[0]).unwrap();
    age(&png.with_extension("json"), 24 * TWO_HOURS);
    more.extend([png.with_extension("json"), png]);
    assert_eq!(prune_dataset(p, 90, 1).unwrap().orphan_sidecars, 0);
    for f in &more {
        assert!(f.exists(), "{}", f.display());
    }
    std::fs::remove_dir_all(p.join("day")).unwrap();
    let beside = labelme.metadata().unwrap().len();
    let kept = [mine, labelme, named.clone(), named.with_extension("json")];
    // ... or a link that leads nowhere.
    #[cfg(not(unix))]
    let linked: [PathBuf; 0] = [];
    #[cfg(unix)]
    let linked = {
        let linked = hand_placed(p, rel, &format!("{S2}.jpg"), 200, 400);
        std::os::unix::fs::symlink(p.join("nowhere"), linked.with_extension("json")).unwrap();
        [linked.clone(), linked.with_extension("json")]
    };
    let own = if cfg!(unix) { (5500, 3) } else { (5300, 2) };
    let u = dataset_usage(p);
    assert_eq!(
        (u.hand_placed_bytes - beside, u.hand_placed_frames),
        own,
        "with the file beside it, like a frame with its sidecar"
    );
    assert_eq!(u.prunable_bytes, 0);
    for (age, cap) in [(90, 0), (0, 1)] {
        let r = prune_dataset(p, age, cap).unwrap();
        assert_eq!((r.deleted, r.failed), (0, 0), "{r:?}");
    }
    for f in kept.iter().chain(&linked) {
        assert!(f.symlink_metadata().is_ok(), "{}", f.display());
    }
}

/// A dataset copied without its index files: the sidecars and the frames' names say what they
/// are, so the caps still hold there.
#[test]
fn a_dataset_copied_without_its_index_is_still_pruned() {
    let d = Tmp::new();
    let p = d.path();
    let rel = "ir/cam/2026-01-01";
    for stem in [S1, S2] {
        dataset_frame(p, rel, stem, 100, 200);
    }
    let day = p.join(rel);
    std::fs::remove_file(day.join(crate::collect::layout::INDEX_FILE)).unwrap();
    let sidecars: u64 = [S1, S2].iter().map(|s| real_sidecar(&day, s)).sum();
    let u = dataset_usage(p);
    assert_eq!(
        (u.prunable_bytes, u.hand_placed_frames),
        (200 + sidecars, 0)
    );
    assert_eq!(prune_dataset(p, 90, 0).unwrap().deleted, 2);
    assert!(!day.exists());
}

#[test]
fn dataset_prune_sweeps_up_machine_label_files_left_without_a_frame() {
    use crate::collect::labels::{self, LabelFile, Status};
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "kept", 100, 1);
    let day = p.join("ir/cam/2026-01-01");
    labels::write(&day.join("orphan.labels.json"), &LabelFile::default()).unwrap();
    let human = LabelFile {
        status: Status::Reviewed,
        ..LabelFile::default()
    };
    labels::write(&day.join("reviewed.labels.json"), &human).unwrap();
    prune_dataset(p, 0, 0).unwrap();
    assert!(!day.join("orphan.labels.json").exists());
    assert!(day.join("reviewed.labels.json").exists());
}

#[test]
fn dataset_prune_by_age_and_size_keeps_the_index_in_step() {
    use crate::collect::layout::{INDEX_FILE, REVIEW_QUEUE_FILE, read_index};
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "old", 100, 200);
    dataset_frame(p, "ir/cam/2026-10-01", "a", 100, 3);
    dataset_frame(p, "ir/cam/2026-10-01", "b", 100, 2);
    dataset_frame(p, "day/cam/2026-10-02", "c", 100, 1);
    std::fs::write(p.join(REVIEW_QUEUE_FILE), b"{}\n").unwrap();
    std::fs::write(p.join("notes.jpg"), b"not in the layout").unwrap();
    std::fs::write(p.join("ir/cam/2026-10-01/keep.txt"), b"x").unwrap();
    // Age: only "old" goes, and its emptied day folder with it.
    let r = prune_dataset(p, 90, 0).unwrap();
    assert_eq!((r.deleted, r.remaining, r.freed_bytes), (1, 3, 200));
    assert!(!p.join("ir/cam/2026-01-01").exists());
    // Size: 3 frames of 200 bytes under a 450-byte cap: the oldest ("a") goes.
    let r = prune_dataset(p, 0, 450).unwrap();
    assert_eq!((r.deleted, r.remaining), (1, 2));
    let idx = read_index(&p.join("ir/cam/2026-10-01").join(INDEX_FILE));
    assert_eq!(idx.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), ["b"]);
    assert!(!p.join("ir/cam/2026-10-01/a.json").exists());
    assert!(p.join("ir/cam/2026-10-01/b.jpg").exists());
    // Files outside the layout stay.
    assert!(p.join(REVIEW_QUEUE_FILE).exists());
    assert!(p.join("notes.jpg").exists());
    assert!(p.join("ir/cam/2026-10-01/keep.txt").exists());
    assert_eq!(
        prune_dataset(&p.join("missing"), 1, 1).unwrap(),
        PruneReport::default()
    );
}

/// Audit 2026-11 phase 1: a stop between two frames ends the pass there, and every day whose
/// frames went has its index rewritten before the next day starts.
#[test]
fn a_stopped_prune_ends_between_frames_with_each_days_index_in_step() {
    use crate::collect::layout::{INDEX_FILE, read_index};
    let d = Tmp::new();
    let p = d.path();
    let (day1, day2) = (p.join("ir/cam/2026-01-01"), p.join("ir/cam/2026-01-02"));
    for (stem, age) in [("a", 30), ("b", 29), ("c", 28)] {
        dataset_frame(p, "ir/cam/2026-01-01", stem, 100, age);
    }
    for (stem, age) in [("d", 20), ("e", 19), ("f", 18)] {
        dataset_frame(p, "ir/cam/2026-01-02", stem, 100, age);
    }
    let ids = |day: &Path| -> Vec<String> {
        read_index(&day.join(INDEX_FILE))
            .into_iter()
            .map(|l| l.id)
            .collect()
    };
    // Stop once "b" is gone: "c" (same day) and the second day stay.
    let stop = || !day1.join("b.jpg").exists();
    let r = prune_dataset_until(p, 0, 1, &stop).unwrap();
    assert!(r.stopped);
    assert_eq!((r.deleted, r.remaining), (2, 4));
    assert_eq!(
        ids(&day1),
        ["c"],
        "the day in hand is rewritten at the stop"
    );
    assert_eq!(ids(&day2), ["d", "e", "f"]);
    assert!(day2.join("d.jpg").is_file());

    // A stop right after the first day: its index (and folder) are done before the next day.
    let seen_at_stop = std::cell::RefCell::new(None);
    let stop = || {
        let gone = !day1.join("c.jpg").exists();
        if gone && seen_at_stop.borrow().is_none() {
            *seen_at_stop.borrow_mut() = Some((day1.exists(), ids(&day2)));
        }
        gone
    };
    let r = prune_dataset_until(p, 0, 1, &stop).unwrap();
    assert!(r.stopped);
    assert_eq!(r.deleted, 1);
    assert_eq!(
        seen_at_stop.into_inner(),
        Some((false, vec!["d".to_string(), "e".into(), "f".into()])),
        "the emptied day was finished before the stop was asked again"
    );

    // A stop asked before anything: nothing goes, and the next pass does the rest.
    let r = prune_dataset_until(p, 0, 1, &|| true).unwrap();
    assert!(r.stopped);
    assert_eq!((r.deleted, r.remaining), (0, 0), "the walk itself stopped");
    let r = prune_dataset(p, 0, 1).unwrap();
    assert!(!r.stopped);
    assert_eq!(r.deleted, 3);
    assert!(!day2.exists());
}

/// The collector thread's flag reaches [`prune_dataset`] through the thread it runs on only.
#[test]
fn prune_dataset_follows_the_stop_flag_of_its_own_thread() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 3);
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(true));
    crate::collect::bind_stop(Some(flag.clone()));
    let r = prune_dataset(p, 0, 1).unwrap();
    assert!(r.stopped && r.deleted == 0);
    // Another thread has no flag.
    let other = p.to_path_buf();
    let r = std::thread::spawn(move || prune_dataset(&other, 0, 1).unwrap())
        .join()
        .unwrap();
    assert!(!r.stopped && r.deleted == 1);
    crate::collect::bind_stop(None);
}

#[test]
fn join_within_waits_for_a_thread_that_ends_and_gives_up_on_one_that_does_not() {
    let quick = std::thread::spawn(|| std::thread::sleep(Duration::from_millis(20)));
    assert!(join_within(quick, Instant::now() + Duration::from_secs(10), "t").is_ok());
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let stuck = std::thread::spawn(move || {
        let _ = rx.recv();
    });
    let started = Instant::now();
    let back = join_within(stuck, Instant::now() + Duration::from_millis(50), "t").unwrap_err();
    assert!(started.elapsed() < Duration::from_secs(5));
    tx.send(()).unwrap();
    back.join().unwrap();
    let panics = std::thread::spawn(|| panic!("test panic"));
    assert!(join_within(panics, Instant::now() + Duration::from_secs(10), "t").is_ok());
}

/// Set the modified time of `p` to `ago` before now.
fn age(p: &Path, ago: Duration) {
    std::fs::File::options()
        .write(true)
        .open(p)
        .unwrap()
        .set_modified(SystemTime::now() - ago)
        .unwrap();
}

const TWO_HOURS: Duration = Duration::from_secs(2 * 3600);
/// Frame stems as the collector writes them.
pub(super) const S1: &str = "20260101T000000000Z_req1";
const S2: &str = "20260101T000001000Z_req2";
const S3: &str = "20260101T000002000Z_req3";

/// Audit 2026-11 phase 2 (R:collect-4): a kill mid-prune (or a failed write) leaves index
/// lines of deleted frames, orphan sidecars and empty day folders; one prune with no caps
/// repairs them all, and leaves what may still be in use or holds human work.
#[test]
fn a_prune_repairs_what_an_interrupted_prune_or_write_left() {
    use crate::collect::labels::{self, LabelFile, Status};
    use crate::collect::layout::{INDEX_FILE, Summary, read_index};
    let d = Tmp::new();
    let p = d.path();
    // A day whose prune was killed after its images went: index, sidecars, no images.
    let gone_day = p.join("ir/cam/2026-01-01");
    dataset_frame(p, "ir/cam/2026-01-01", S1, 100, 1);
    dataset_frame(p, "ir/cam/2026-01-01", S2, 100, 1);
    for stem in [S1, S2] {
        real_sidecar(&gone_day, stem);
        std::fs::remove_file(gone_day.join(format!("{stem}.jpg"))).unwrap();
    }
    // A day that keeps a frame, with a dangling line and an orphan sidecar beside it.
    let kept_day = p.join("day/yard/2026-01-02");
    dataset_frame(p, "day/yard/2026-01-02", "kept", 100, 1);
    dataset_frame(p, "day/yard/2026-01-02", S1, 100, 1);
    real_sidecar(&kept_day, S1);
    std::fs::remove_file(kept_day.join(format!("{S1}.jpg"))).unwrap();
    // Left alone: a fresh orphan sidecar (its writer may be mid-way), one whose frame holds a
    // reviewed label file, a .json that is no frame's, and a reviewed label file.
    real_sidecar(&kept_day, S2);
    age(&kept_day.join(format!("{S2}.json")), Duration::ZERO);
    real_sidecar(&kept_day, S3);
    let reviewed = LabelFile {
        status: Status::Reviewed,
        ..LabelFile::default()
    };
    labels::write(&kept_day.join(format!("{S3}.labels.json")), &reviewed).unwrap();
    std::fs::write(kept_day.join("notes.json"), b"{}").unwrap();
    age(&kept_day.join("notes.json"), TWO_HOURS);
    // An empty day folder a failed write left, alone in its camera folder.
    let empty_day = p.join("night/porch/2026-01-03");
    std::fs::create_dir_all(&empty_day).unwrap();
    // Temporary files: write_atomic's exact shape goes when old, anything else stays.
    let temp = kept_day.join(format!(
        ".kept.jpg.{}.tmp",
        "0123456789abcdef0123456789abcdef"
    ));
    let fresh_temp = kept_day.join(format!(
        ".kept.json.{}.tmp",
        "fedcba9876543210fedcba9876543210"
    ));
    let lookalike = kept_day.join(".mine.tmp");
    for t in [&temp, &fresh_temp, &lookalike] {
        std::fs::write(t, b"t").unwrap();
    }
    age(&temp, TWO_HOURS);
    age(&lookalike, TWO_HOURS);

    assert_eq!(Summary::scan(p).frames, 4, "the dangling lines are counted");
    let r = prune_dataset(p, 0, 0).unwrap();
    assert_eq!((r.deleted, r.failed, r.repaired_days), (0, 0, 3), "{r:?}");
    assert_eq!(
        r.orphan_sidecars, 3,
        "two in the gone day, one beside 'kept'"
    );
    assert!(!gone_day.exists(), "the emptied day folder goes");
    assert!(!p.join("ir").exists(), "and its camera and scene folders");
    assert!(
        !p.join("night/porch").exists(),
        "the empty day and its camera"
    );
    let ids: Vec<String> = read_index(&kept_day.join(INDEX_FILE))
        .into_iter()
        .map(|l| l.id)
        .collect();
    assert_eq!(ids, ["kept"]);
    assert_eq!(Summary::scan(p).frames, 1);
    for f in [
        "kept.jpg".to_string(),
        "kept.json".into(),
        format!("{S2}.json"),
        format!("{S3}.json"),
        format!("{S3}.labels.json"),
        "notes.json".into(),
    ] {
        assert!(kept_day.join(&f).exists(), "{f} stays");
    }
    assert!(!kept_day.join(format!("{S1}.json")).exists());
    assert!(!temp.exists());
    assert!(fresh_temp.exists() && lookalike.exists());
    // Nothing left to repair: a second pass does nothing.
    let r = prune_dataset(p, 0, 0).unwrap();
    assert_eq!((r.repaired_days, r.orphan_sidecars), (0, 0));
}

/// The emptied-folder removal holds the index lock: an import that made the day folder and
/// takes the lock to list its frame never sees it go under it.
#[test]
fn an_empty_day_is_not_removed_while_another_process_holds_the_index_lock() {
    use crate::collect::layout::{INDEX_FILE, INDEX_LOCK_FILE, read_index};
    let d = Tmp::new();
    let p = d.path();
    let day = p.join("ir/cam/2026-01-04");
    std::fs::create_dir_all(&day).unwrap();
    let held = std::fs::File::create(p.join(INDEX_LOCK_FILE)).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let prune = {
        let p = p.to_path_buf();
        std::thread::spawn(move || prune_dataset(&p, 0, 0).unwrap())
    };
    std::thread::sleep(Duration::from_millis(200));
    assert!(!prune.is_finished(), "the prune waits for the index lock");
    assert!(day.is_dir(), "nothing is removed meanwhile");
    // The other process writes its frame and lists it, then lets go.
    std::fs::write(day.join(format!("{S1}.jpg")), b"x").unwrap();
    std::fs::write(day.join(format!("{S1}.json")), b"{}").unwrap();
    let line = crate::collect::record::IndexLine {
        id: S1.into(),
        timestamp: "t".into(),
        scene: "ir".into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: vec![crate::collect::Bucket::Empty],
        labels: Vec::new(),
        bytes: 2,
    };
    crate::collect::layout::append_line(
        &day.join(INDEX_FILE),
        &serde_json::to_string(&line).unwrap(),
    )
    .unwrap();
    fs4::FileExt::unlock(&held).unwrap();
    let r = prune.join().unwrap();
    assert_eq!(r.repaired_days, 1);
    assert!(day.join(format!("{S1}.jpg")).is_file());
    assert_eq!(read_index(&day.join(INDEX_FILE)).len(), 1);
}

#[cfg(unix)]
#[test]
fn dataset_prune_ignores_symlinked_frames() {
    let d = Tmp::new();
    let outside = Tmp::new();
    std::fs::write(outside.path().join("t.jpg"), vec![0u8; 4096]).unwrap();
    let day = d.path().join("ir/cam/2026-10-01");
    std::fs::create_dir_all(&day).unwrap();
    std::os::unix::fs::symlink(outside.path().join("t.jpg"), day.join("l.jpg")).unwrap();
    let r = prune_dataset(d.path(), 0, 1).unwrap();
    assert_eq!(r.deleted, 0);
    assert!(outside.path().join("t.jpg").exists());
}

#[test]
fn missing_dir_is_fine() {
    let d = Tmp::new();
    let r = prune_saved_images(&d.path().join("nope"), 1, 1, &CancellationToken::new()).unwrap();
    assert_eq!(r, PruneReport::default());
}

#[test]
fn free_space_of_a_real_dir_is_known() {
    let d = Tmp::new();
    // Absurd threshold: always warns; zero threshold: never.
    assert!(free_space_warning(d.path(), u64::MAX / BYTES_PER_MB).is_some());
    assert!(free_space_warning(d.path(), 0).is_none());
    assert!(free_space_warning(&d.path().join("not/yet"), 0).is_none());
}

// --- Audit 2026-11 phase 6: prune cost, cancel, idle walks ---

/// A day folder's label file marking the frame `<day>/<stem>.jpg` reviewed (human work).
pub(super) fn review(day: &Path, stem: &str) {
    use crate::collect::labels::{self, LabelFile, Status};
    labels::write(
        &labels::path_of_frame(&day.join(format!("{stem}.jpg"))),
        &LabelFile {
            status: Status::Reviewed,
            ..LabelFile::default()
        },
    )
    .unwrap();
}

/// S1 review: macOS metadata files copied in with a folder (`._<name>`, `.DS_Store`) are not
/// saved images, even when named like one, and are never listed or pruned (as the dataset
/// walk skips them, [`layout::is_os_metadata`]).
#[test]
fn os_metadata_files_are_not_saved_images() {
    let d = Tmp::new();
    for name in [
        "a_od.jpg",
        "a.jpg",
        "._a_od.jpg",
        "._a.jpg",
        "._b_od.jpg",
        ".DS_Store",
    ] {
        std::fs::write(d.path().join(name), b"x").unwrap();
    }
    let (entries, pairs) = saved_images(d.path()).unwrap();
    let names: Vec<String> = entries
        .iter()
        .map(|(p, _, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, ["a_od.jpg"]);
    assert_eq!(pairs.len(), 1);
    let r = prune_saved_images(d.path(), 0, 0, &CancellationToken::new()).unwrap();
    assert_eq!(r.remaining, 1, "{r:?}");
    for name in ["._a_od.jpg", "._a.jpg", "._b_od.jpg", ".DS_Store"] {
        assert!(d.path().join(name).exists(), "{name}");
    }
}

/// RA-115: the sweeper parks for its whole (30 s) first delay and still ends within a second
/// of a cancel, a parent token's included; nothing ran meanwhile.
#[test]
fn the_sweeper_stops_within_a_second_of_a_cancel() {
    let d = Tmp::new();
    let root = d.path().to_path_buf();
    let ticks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = ticks.clone();
    let parent = CancellationToken::new();
    let h = spawn_sweeper(
        Arc::new(move || {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            SweeperConfig {
                save_image_dir: None,
                max_age_days: 0,
                max_mb: 0,
                data_root: root.clone(),
                min_free_mb: 0,
                dataset: None,
                storage: None,
            }
        }),
        parent.child_token(),
    );
    std::thread::sleep(Duration::from_millis(100));
    let cancelled = Instant::now();
    parent.cancel();
    assert!(
        join_within(h, cancelled + Duration::from_secs(1), "retention").is_ok(),
        "the sweeper was still napping a second after the cancel"
    );
    assert_eq!(ticks.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// The oldest deletable frame left is reported, so the collector knows when the age cap has
/// work again without walking.
#[test]
fn a_prune_reports_the_oldest_deletable_frame_left() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "old", 100, 100);
    dataset_frame(p, "ir/cam/2026-02-01", "mid", 100, 60);
    dataset_frame(p, "ir/cam/2026-03-01", "new", 100, 10);
    review(&p.join("ir/cam/2026-02-01"), "mid");
    let r = prune_dataset(p, 90, 0).unwrap();
    assert_eq!(r.deleted, 1);
    let oldest = r.oldest_prunable.unwrap();
    let age = SystemTime::now().duration_since(oldest).unwrap();
    assert!(
        age > Duration::from_secs(9 * SECS_PER_DAY) && age < Duration::from_secs(11 * SECS_PER_DAY),
        "{age:?}: the reviewed frame is not deletable, the deleted one is gone"
    );
    let s = dataset_survey(p, &mut DayCache::default());
    assert_eq!(s.oldest_prunable, Some(oldest));
    assert_eq!(s.usage, r.usage);
}

/// The lock file `name` of the dataset `dir` as another process holds it: a handle of its own.
pub(super) fn hold(dir: &Path, name: &str) -> std::fs::File {
    let f = std::fs::File::create(dir.join(name)).unwrap();
    fs4::FileExt::try_lock(&f).unwrap();
    f
}

pub(super) fn index_ids(day: &Path) -> Vec<String> {
    crate::collect::layout::read_index(&day.join(crate::collect::layout::INDEX_FILE))
        .into_iter()
        .map(|l| l.id)
        .collect()
}

/// D6: another process writing labels may be writing those of the very frame a pass would delete,
/// so a label lock that stays held ends the pass: the day in hand gets its index in step and the
/// next pass goes on.
#[test]
fn a_held_label_lock_ends_the_pass_with_the_days_index_in_step() {
    let d = Tmp::new();
    let p = d.path();
    let (day1, day2) = (p.join("ir/cam/2026-01-01"), p.join("ir/cam/2026-01-02"));
    for (stem, age) in [("a", 30), ("b", 29), ("c", 28)] {
        dataset_frame(p, "ir/cam/2026-01-01", stem, 100, age);
    }
    dataset_frame(p, "ir/cam/2026-01-02", "d", 100, 20);
    // The other process takes the lock once "a" is gone.
    let held = std::cell::RefCell::new(None);
    let take = || {
        if !day1.join("a.jpg").exists() && held.borrow().is_none() {
            *held.borrow_mut() = Some(hold(p, ".labels.lock"));
        }
        false
    };
    let r = prune_dataset_until(p, 0, 1, &take).unwrap();
    assert_eq!((r.deleted, r.remaining, r.failed), (1, 3, 0), "{r:?}");
    assert_eq!((r.busy, r.stopped), (Some(".labels.lock"), false));
    assert_eq!(r.usage.prunable_bytes, 600);
    assert!(r.oldest_prunable.is_some());
    assert_eq!(index_ids(&day1), ["b", "c"]);
    for left in [day1.join("b.jpg"), day1.join("b.json"), day2.join("d.jpg")] {
        assert!(left.is_file(), "{} stays", left.display());
    }
    drop(held);
    let r = prune_dataset(p, 0, 1).unwrap();
    assert_eq!((r.deleted, r.remaining, r.busy), (3, 0, None));
}

/// A label lock that cannot work (a network share; here a folder in its place) is not a held one:
/// such a dataset is still cleaned.
#[test]
fn a_label_lock_that_cannot_work_does_not_end_the_pass() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 30);
    std::fs::create_dir(p.join(".labels.lock")).unwrap();
    assert_eq!(prune_dataset(p, 0, 1).unwrap().deleted, 1);
    assert!(!p.join("ir").exists());
}

/// Each day whose index lock is not had would cost its full wait: the first one ends the pass.
#[test]
fn a_held_index_lock_ends_the_pass_at_the_first_day() {
    let d = Tmp::new();
    let p = d.path();
    let days = ["ir/cam/2026-01-01", "ir/cam/2026-01-02"];
    for rel in days {
        dataset_frame(p, rel, "a", 100, 30);
    }
    let held = hold(p, crate::collect::layout::INDEX_LOCK_FILE);
    crate::collect::layout::wait_for_index(Duration::from_millis(100));
    let r = prune_dataset(p, 0, 1).unwrap();
    assert_eq!((r.deleted, r.remaining), (1, 1), "{r:?}");
    assert_eq!(r.busy, Some(".index.lock"));
    assert!(!p.join(days[0]).join("a.jpg").exists());
    assert!(p.join(days[1]).join("a.jpg").is_file());
    // Days to repair: the same.
    std::fs::remove_file(p.join(days[1]).join("a.jpg")).unwrap();
    let r = prune_dataset(p, 0, 0).unwrap();
    assert_eq!((r.deleted, r.repaired_days), (0, 0), "{r:?}");
    assert_eq!(r.busy, Some(".index.lock"));
    drop(held);
    crate::collect::layout::wait_for_index(crate::collect::layout::INDEX_LOCK_WAIT);
    assert_eq!(prune_dataset(p, 0, 0).unwrap().repaired_days, 2);
    assert!(!p.join(days[0]).exists());
    assert!(index_ids(&p.join(days[1])).is_empty());
}

/// N85: a label file goes only when its image is not there, not when the system would not look
/// at it (here a symlink loop). Its index line stays as well, and is nothing to repair.
#[cfg(unix)]
#[test]
fn an_image_that_cannot_be_looked_at_keeps_its_label_file_and_line() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 1);
    let day = p.join("ir/cam/2026-01-01");
    std::os::unix::fs::symlink("b.jpg", day.join("b.jpg")).unwrap();
    let machine = crate::collect::labels::LabelFile::default();
    crate::collect::labels::write(&day.join("b.labels.json"), &machine).unwrap();
    let index = day.join(crate::collect::layout::INDEX_FILE);
    let line = std::fs::read_to_string(&index).unwrap();
    std::fs::write(&index, line.clone() + &line.replace("\"a\"", "\"b\"")).unwrap();
    for _ in 0..2 {
        assert_eq!(prune_dataset(p, 0, 0).unwrap().repaired_days, 0);
    }
    assert!(day.join("b.labels.json").is_file());
    assert_eq!(index_ids(&day), ["a", "b"]);
}

/// D7: a line that names no frame is kept and is nothing to repair, else every pass would report
/// the day as repaired. With the last image gone it goes, also after a pass that was killed
/// before it came to the index.
#[test]
fn a_damaged_index_line_is_not_repaired_again_and_again() {
    use crate::collect::layout::INDEX_FILE;
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 1);
    let day = p.join("ir/cam/2026-01-01");
    let index = day.join(INDEX_FILE);
    let mut bytes = std::fs::read(&index).unwrap();
    let at = bytes.windows(4).position(|w| w == b"\"a\",").unwrap() + 1;
    bytes[at] = 0xff;
    std::fs::write(&index, &bytes).unwrap();
    assert_eq!(prune_dataset(p, 0, 0).unwrap().repaired_days, 0);
    assert_eq!(std::fs::read(&index).unwrap(), bytes);
    for ext in ["jpg", "json"] {
        std::fs::remove_file(day.join(format!("a.{ext}"))).unwrap();
    }
    assert_eq!(prune_dataset(p, 0, 0).unwrap().repaired_days, 1);
    assert!(!p.join("ir").exists());
}

/// A day the pass set out to put in step is put in step before it ends at a held label lock, also
/// when none of its frames went yet.
#[test]
fn a_held_label_lock_still_leaves_the_day_in_hand_in_step() {
    let d = Tmp::new();
    let p = d.path();
    let day = p.join("ir/cam/2026-01-01");
    for stem in ["a", "b"] {
        dataset_frame(p, "ir/cam/2026-01-01", stem, 100, 30);
    }
    std::fs::remove_file(day.join("b.jpg")).unwrap();
    // Asked once for the day of the walk, once after it, then for each frame.
    let (asked, held) = (std::cell::Cell::new(0), std::cell::RefCell::new(None));
    let take = || {
        asked.set(asked.get() + 1);
        if asked.get() == 3 {
            *held.borrow_mut() = Some(hold(p, ".labels.lock"));
        }
        false
    };
    let r = prune_dataset_until(p, 0, 1, &take).unwrap();
    assert!(held.borrow().is_some());
    assert_eq!((r.deleted, r.repaired_days), (0, 1), "{r:?}");
    assert_eq!(r.busy, Some(".labels.lock"));
    assert_eq!(index_ids(&day), ["a"]);
    assert!(day.join("a.jpg").is_file());
}

/// A doomed frame whose day folder is not there any more (a share that went) is not protected: nothing
/// is known of it. It could not be deleted, and the figures stay as they were counted.
#[test]
fn a_doomed_frame_whose_day_folder_is_gone_counts_as_failed() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 30);
    // Asked once for the day of the walk, once after it, then for each frame.
    let asked = std::cell::Cell::new(0);
    let goes = || {
        asked.set(asked.get() + 1);
        if asked.get() == 3 {
            std::fs::remove_dir_all(p.join("ir")).unwrap();
        }
        false
    };
    let r = prune_dataset_until(p, 0, 1, &goes).unwrap();
    assert_eq!((r.deleted, r.failed, r.remaining), (0, 1, 1), "{r:?}");
    let u = r.usage;
    assert_eq!((u.prunable_bytes, u.protected_frames), (200, 0), "{u:?}");
    assert!(r.oldest_prunable.is_some());
}

/// The dataset folder went after the walk: no day is put in step, and no other program is blamed for it.
#[test]
fn a_dataset_folder_that_goes_during_a_pass_repairs_nothing_and_blames_no_lock() {
    let d = Tmp::new();
    let p = d.path().join("dataset");
    for (rel, stem) in [("ir/cam/2026-01-01", "a"), ("ir/cam/2026-01-02", "b")] {
        dataset_frame(&p, rel, stem, 100, 30);
        dataset_frame(&p, rel, "gone", 100, 30);
        std::fs::remove_file(p.join(rel).join("gone.jpg")).unwrap();
    }
    // Asked once for each day of the walk, once after it, then for each frame.
    let asked = std::cell::Cell::new(0);
    let goes = || {
        asked.set(asked.get() + 1);
        if asked.get() == 4 {
            std::fs::remove_dir_all(&p).unwrap();
        }
        false
    };
    let r = prune_dataset_until(&p, 0, 1, &goes).unwrap();
    assert_eq!((r.deleted, r.failed), (0, 2), "{r:?}");
    assert_eq!((r.repaired_days, r.busy), (0, None), "{r:?}");
}

/// Lock files that lead nowhere (links to a drive that is gone) cannot work, but the dataset folder is
/// there: it is still cleaned, and its indexes are put in step.
#[cfg(unix)]
#[test]
fn lock_files_that_lead_nowhere_do_not_stop_the_clean_up() {
    let d = Tmp::new();
    let p = d.path();
    dataset_frame(p, "ir/cam/2026-01-01", "a", 100, 30);
    dataset_frame(p, "ir/cam/2026-01-01", "b", 100, 1);
    for lock in [".labels.lock", crate::collect::layout::INDEX_LOCK_FILE] {
        std::os::unix::fs::symlink(p.join("none").join(lock), p.join(lock)).unwrap();
    }
    let r = prune_dataset(p, 10, 0).unwrap();
    assert_eq!((r.deleted, r.failed, r.busy), (1, 0, None), "{r:?}");
    assert_eq!(index_ids(&p.join("ir/cam/2026-01-01")), ["b"]);
}

/// N91: a prune that could not list a folder to its end deletes no frame it would keep otherwise: it
/// works on fewer days.
#[test]
fn a_folder_not_listed_to_its_end_never_leads_to_more_deletions() {
    let d = Tmp::new();
    let p = d.path();
    let dates = ["2026-01-01", "2026-01-02", "2026-10-01"];
    for (date, age) in dates.iter().zip([200, 199, 1]) {
        dataset_frame(p, &format!("ir/cam/{date}"), "a", 100, age);
    }
    let there = |date: &str| p.join("ir/cam").join(date).join("a.jpg").exists();
    for (folder, after) in [("ir", 0), ("ir/cam", 0), ("ir/cam", 1), ("ir/cam", 2)] {
        let broken = crate::collect::layout::break_off(&p.join(folder), after);
        let r = prune_dataset(p, 90, 0).unwrap();
        drop(broken);
        assert_eq!(r.failed, 0, "{r:?}");
        assert!(r.deleted <= after, "{r:?}");
        assert!(there("2026-10-01"), "young");
    }
    // Listed whole, the pass does what is left.
    prune_dataset(p, 90, 0).unwrap();
    assert_eq!(dates.map(there), [false, false, true]);
}
