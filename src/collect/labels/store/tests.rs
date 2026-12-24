//! Tests of the label files' store ([`super`]): what a save does with a stored file it cannot read, of a
//! newer version or damaged.

use super::super::tests::classes;
use super::super::{LOCK_FILE, Status, normalize};
use super::*;

/// What a save sends in the tests below.
fn skipped() -> LabelFile {
    LabelFile {
        status: Status::Skipped,
        ..LabelFile::default()
    }
}

/// The file names beside `path`, sorted, the lock file aside.
fn beside(path: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n != LOCK_FILE)
        .collect();
    v.sort();
    v
}

/// A stored file of `bytes` that a save must leave alone, with and without its revision:
/// `refused` is the answer, and nothing beside it is made.
fn never_replaced(tag: &str, bytes: &[u8], refused: fn(&NotWritten) -> bool) {
    let dir = crate::test_dirs::TempDir::new(tag);
    let p = dir.join("a.labels.json");
    std::fs::write(&p, bytes).unwrap();
    let revision = revision_of(Some(bytes));
    for expected in [None, Some(revision.as_str())] {
        let e = write_checked(&p, expected, |stored| {
            assert!(stored.is_none());
            Ok(skipped())
        })
        .expect_err("saved over it");
        assert!(refused(&e), "{expected:?}: {e:?}");
        assert_eq!(std::fs::read(&p).unwrap(), bytes, "{expected:?}");
        assert_eq!(beside(&p), ["a.labels.json"], "{expected:?}");
    }
}

/// D1: a file that cannot be read is never replaced or moved. One over the size a label file
/// is read to fails the same way on every system.
#[test]
fn a_save_leaves_a_label_file_it_cannot_read() {
    let big = vec![b' '; usize::try_from(MAX_LABEL_FILE_BYTES).unwrap() + 1];
    never_replaced("labels-unreadable", &big, |e| {
        matches!(e, NotWritten::Unreadable(_))
    });
}

/// The same for one the system refuses to open.
#[cfg(unix)]
#[test]
fn a_save_leaves_a_label_file_it_may_not_open() {
    use std::os::unix::fs::PermissionsExt as _;
    let mode = |p: &Path, m: u32| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
    };
    let dir = crate::test_dirs::TempDir::new("labels-denied");
    let p = dir.join("a.labels.json");
    write(&p, &LabelFile::default()).unwrap();
    let (before, rev) = (std::fs::read(&p).unwrap(), revision(&p).unwrap());
    mode(&p, 0o000);
    if std::fs::read(&p).is_ok() {
        return; // root reads it anyway
    }
    for expected in [None, Some(rev.as_str())] {
        let e = write_checked(&p, expected, |_| Ok(skipped())).expect_err("saved over it");
        assert!(matches!(e, NotWritten::Unreadable(_)), "{e:?}");
    }
    mode(&p, 0o600);
    assert_eq!(std::fs::read(&p).unwrap(), before);
    assert_eq!(beside(&p), ["a.labels.json"]);
}

/// D1: a newer build's file is whole, not damaged: whether this build can parse the rest or
/// not, it is neither replaced nor set aside, and every reader says it is newer.
#[test]
fn a_save_leaves_a_label_file_of_a_newer_version() {
    for text in [
        r#"{"version": 2, "status": "reviewed", "boxes": []}"#,
        r#"{"version": 2, "status": {"by": "ann"}, "boxes": {"0": "car"}}"#,
        r#"{"boxes": "packed", "version": 4294967296}"#,
    ] {
        never_replaced("labels-newer", text.as_bytes(), |e| {
            matches!(e, NotWritten::Newer(_))
        });
        let e = parse(Path::new("a"), text.as_bytes()).unwrap_err();
        assert!(e.to_string().contains("is newer than this build"), "{e}");
    }
    // No newer version: a damaged file, whatever else is wrong with it.
    for text in [
        "",
        "{",
        r#"{"version": 1, "boxes": 3}"#,
        r#"{"version": "2"}"#,
        r#"{"version": 2, "boxes": ["#,
        "[]x",
    ] {
        let r = parse_bytes(text.as_bytes());
        assert!(matches!(r, Err(Unparsed::Damaged(_))), "{text}: {r:?}");
    }
}

/// D1: a file that does not parse is kept beside the new one, byte for byte, once per content.
#[test]
fn a_save_sets_a_damaged_label_file_aside_first() {
    let dir = crate::test_dirs::TempDir::new("labels-damaged");
    let p = dir.join("a.labels.json");
    let damaged = br#"{"version": 1, "status": "reviewed", "boxes": [{"la"#;
    let rev = revision_of(Some(damaged));
    for expected in [None, Some(rev.as_str())] {
        std::fs::write(&p, damaged).unwrap();
        let done = write_checked(&p, expected, |stored| {
            assert!(stored.is_none());
            Ok(skipped())
        })
        .unwrap();
        let aside = done.aside.expect("set aside");
        assert_eq!(std::fs::read(&aside).unwrap(), damaged);
        assert_eq!(read(&p).unwrap(), Some(skipped()));
        let names = beside(&p);
        assert_eq!(names.len(), 2, "{names:?}");
        assert!(names[1].starts_with("a.labels.json.corrupt-"), "{names:?}");
    }
    // A stale revision stays a conflict: nothing is written or set aside.
    std::fs::write(&p, b"other damage").unwrap();
    let e = write_checked(&p, Some(&rev), |_| Ok(skipped())).unwrap_err();
    assert!(matches!(e, NotWritten::Conflict(_)), "{e:?}");
    assert_eq!(std::fs::read(&p).unwrap(), b"other damage");
    assert_eq!(beside(&p).len(), 2);
}

/// D1: when no copy can be kept, or the sent file is refused, the damaged file stays and
/// nothing is made beside it.
#[test]
fn a_damaged_label_file_stays_when_the_save_does_not_go_ahead() {
    let dir = crate::test_dirs::TempDir::new("labels-damaged-kept");
    let p = dir.join("a.labels.json");
    std::fs::write(&p, b"damaged").unwrap();
    let rev = revision(&p).unwrap();
    for expected in [None, Some(rev.as_str())] {
        let full = |_: &Path, _: &[u8]| Err(std::io::Error::other("disk full"));
        let e =
            write_checked_with(&p, expected, |_| Ok(skipped()), &full).expect_err("saved over it");
        assert!(matches!(e, NotWritten::NotSetAside(_)), "{e:?}");
        let e = write_checked(&p, expected, |_| bail!("no")).unwrap_err();
        assert!(matches!(e, NotWritten::Invalid(_)), "{e:?}");
        assert_eq!(std::fs::read(&p).unwrap(), b"damaged");
        assert_eq!(beside(&p), ["a.labels.json"]);
    }
}

/// D2: an overlap suggestion stored with too long a reason reads shortened, so its frame
/// saves; the revision is of the bytes as they are.
#[test]
fn a_stored_reason_that_is_too_long_no_longer_blocks_the_save() {
    let dir = crate::test_dirs::TempDir::new("labels-long-why");
    let p = dir.join("a.labels.json");
    let long = overlaps::Suggestion {
        a: [0.0, 0.0, 40.0, 40.0],
        b: [5.0, 5.0, 25.0, 25.0],
        verdict: overlaps::Verdict::Unclear,
        why: "detecteur_\u{e9} ".repeat(60),
        kept_score: None,
        other_score: None,
        low_confidence: false,
        weak: false,
    };
    let stored = LabelFile {
        overlap_suggestions: vec![long.clone()],
        ..LabelFile::default()
    };
    write(&p, &stored).unwrap();
    let bytes = std::fs::read(&p).unwrap();
    let (served, rev) = read_with_revision(&p).unwrap();
    let served = served.unwrap();
    assert_eq!(rev, revision_of(Some(&bytes)));
    let why = &served.overlap_suggestions[0].why;
    assert!(why.chars().count() <= overlaps::MAX_WHY_LEN, "{why}");
    assert!(long.why.starts_with(why.trim_end_matches('\u{2026}')));
    let done = write_checked(&p, Some(&rev), |_| {
        normalize(served.clone(), &classes(), 64, 48, "now")
    });
    assert_eq!(
        done.unwrap().file.overlap_suggestions,
        served.overlap_suggestions
    );
}
