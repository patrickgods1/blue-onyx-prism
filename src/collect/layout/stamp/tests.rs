//! Tests of the stamps ([`super`]): when a day counts as changed, by the rule of each cache, and which
//! index lengths tell of another writer.

use super::super::tests::index_line;
use super::super::{append_index, create_folder};
use super::*;
use crate::test_dirs::TempDir;

/// The day folder `<root>/ir/<camera>/2026-10-22`.
fn day(root: &Path, camera: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    for name in ["ir", camera, "2026-10-22"] {
        p = p.join(name);
        create_folder(&p).unwrap();
    }
    p
}

/// The newest time a stamp of `day` has.
fn newest(day: &Path) -> SystemTime {
    let of = |p: &Path| std::fs::metadata(p).unwrap().modified().unwrap();
    of(day).max(of(&day.join(INDEX_FILE)))
}

/// A stamp is relied on from exactly the window after the last change on. The two caches differ in
/// one case, a clock set back: the day cache reads the day again, the review index does not.
#[test]
fn a_stamp_is_relied_on_only_past_the_window() {
    let root = TempDir::new("day-stamp");
    let day = day(&root, "cam");
    append_index(&day, &index_line("a", "ir", &[])).unwrap();
    let at = |after: Duration| DayStamp::of(&day, newest(&day) + after);
    let millis = Duration::from_millis;

    let fresh = at(millis(1999));
    assert_eq!(fresh.settled(), None);
    assert!(at(millis(9000)).changed_from(&fresh), "read again once");
    let old = at(millis(2000));
    assert_eq!(old.settled(), Some(old));
    assert!(!at(millis(9000)).changed_from(&old));
    assert_eq!(at(millis(9000)).settled(), Some(old));

    let set_back = DayStamp::of(&day, newest(&day) - millis(9000));
    assert_eq!(set_back.settled(), None);
    assert!(!set_back.changed_from(&old));

    append_index(&day, &index_line("b", "ir", &[])).unwrap();
    assert!(at(millis(9000)).changed_from(&old), "a line more");
    let gone = DayStamp::of(&root.join("ir/none/2026-10-22"), SystemTime::now());
    assert_eq!(gone.settled(), None, "a day that is not there");
}

/// A line of another writer shows whatever the order of the appends, and stays shown until the
/// lengths are taken again; the collector's own lines never do.
#[test]
fn the_lengths_tell_another_writers_lines_from_ones_own() {
    let root = TempDir::new("index-lengths");
    let (a, b) = (day(&root, "a"), day(&root, "b"));
    let line = |id: &str| index_line(id, "ir", &["person", "D\u{fc}ne"]);
    let mut known = IndexLengths::of(&root);
    let changed = |known: &IndexLengths| IndexLengths::of(&root).changed_from(known, &root);
    for (day, id) in [(&a, "1"), (&a, "2"), (&b, "3")] {
        append_index(day, &line(id)).unwrap();
        known.appended(day, &line(id));
        assert!(!changed(&known), "{id}: one's own");
    }
    // Theirs between two of one's own, of the same length even.
    append_index(&a, &line("4")).unwrap();
    append_index(&a, &line("5")).unwrap();
    known.appended(&a, &line("5"));
    assert!(changed(&known));
    append_index(&a, &line("6")).unwrap();
    known.appended(&a, &line("6"));
    assert!(changed(&known), "not forgotten");
    known = IndexLengths::of(&root);
    assert!(!changed(&known));
    // A new day, and one that went.
    let c = day(&root, "c");
    assert!(!changed(&known), "a day without a frame");
    append_index(&c, &line("7")).unwrap();
    assert!(changed(&known));
    known = IndexLengths::of(&root);
    std::fs::remove_dir_all(&c).unwrap();
    assert!(changed(&known));
}

/// A day that is not listed any more is a change only when it is certainly gone; none listed at all
/// never is one.
#[test]
fn a_day_that_is_not_listed_is_not_gone_for_that() {
    let root = TempDir::new("index-lengths-unlisted");
    let (a, b) = (day(&root, "a"), day(&root, "b"));
    for day in [&a, &b] {
        append_index(day, &index_line("1", "ir", &[])).unwrap();
    }
    let known = IndexLengths::of(&root);
    let mut now = IndexLengths::of(&root);
    now.days.remove(&b);
    assert!(!now.changed_from(&known, &root), "still there");
    std::fs::remove_dir_all(&b).unwrap();
    assert!(now.changed_from(&known, &root), "deleted");
    assert!(!now.changed_from(&known, &root.join("no-such-share")));
    std::fs::remove_dir_all(&a).unwrap();
    assert!(!IndexLengths::of(&root).changed_from(&known, &root));
}

/// An index not found during the scan leaves no known length behind: a camera folder that went after
/// the listing (its share dropped, its drive was unmounted) is a change once it is back.
#[test]
fn a_camera_that_goes_during_the_scan_and_comes_back_is_a_change() {
    use super::super::names::day_dirs_checked;
    use super::super::summary::Summary;
    let root = TempDir::new("index-lengths-away");
    let (a, b) = (day(&root, "a"), day(&root, "b"));
    for day in [&a, &b] {
        append_index(day, &index_line("1", "ir", &[])).unwrap();
    }
    let lengths = IndexLengths::of(&root);
    let listed = day_dirs_checked(&root);
    let (camera, away) = (root.join("ir/b"), root.join("away"));
    std::fs::rename(&camera, &away).unwrap();
    let scan = Summary::scan_days(&root, listed);
    assert_eq!(scan.summary.frames, 1);
    let known = lengths.only_read(&scan);
    let changed = || IndexLengths::of(&root).changed_from(&known, &root);
    let while_away = changed();
    std::fs::rename(&away, &camera).unwrap();
    assert_eq!((while_away, changed()), (false, true));
}

/// An index of blank lines, or an empty one, was read: it brings no scan on.
#[test]
fn an_index_without_a_frame_in_it_is_a_known_one() {
    use super::super::summary::Summary;
    let root = TempDir::new("index-lengths-blank");
    std::fs::write(day(&root, "a").join(INDEX_FILE), b"\n\n\n").unwrap();
    std::fs::write(day(&root, "b").join(INDEX_FILE), b"").unwrap();
    day(&root, "c");
    let known = IndexLengths::of(&root).only_read(&Summary::scan_checked(&root));
    assert!(!IndexLengths::of(&root).changed_from(&known, &root));
}
