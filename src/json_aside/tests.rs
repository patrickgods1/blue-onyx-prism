//! Tests of setting a damaged JSON store aside ([`super`]): the names, the copy when a rename fails,
//! and one copy per content.

use super::*;
use crate::test_dirs::TempDir;

fn listed(path: &Path, tag: &str) -> Vec<PathBuf> {
    let mut v = asides(path, tag);
    v.sort();
    v
}

#[test]
fn missing_is_none_and_a_folder_is_unreadable() {
    let dir = TempDir::new("json-aside-read");
    let p = dir.join("store.json");
    assert!(read_retrying(&p).unwrap().is_none());
    assert!(open_retrying(&p).unwrap().is_none());
    std::fs::write(&p, b"[1]").unwrap();
    assert_eq!(read_retrying(&p).unwrap().unwrap(), b"[1]");
    let mut s = String::new();
    open_retrying(&p)
        .unwrap()
        .unwrap()
        .read_to_string(&mut s)
        .unwrap();
    assert_eq!(s, "[1]");
    std::fs::remove_file(&p).unwrap();
    std::fs::create_dir(&p).unwrap();
    assert!(read_retrying(&p).is_err());
    assert!(open_retrying(&p).is_err());
}

/// QA-057: two asides in the same second get two names; the first keeps the plain one.
#[test]
fn a_second_aside_in_the_same_second_gets_its_own_name() {
    let dir = TempDir::new("json-aside-names");
    let p = dir.join("benchmark.json");
    std::fs::write(&p, b"one").unwrap();
    let (a, how) = move_or_copy_aside(&p, "bad").unwrap();
    assert_eq!(how, Aside::Moved);
    std::fs::write(&p, b"two").unwrap();
    let (b, _) = move_or_copy_aside(&p, "bad").unwrap();
    assert_ne!(a, b);
    assert_eq!(std::fs::read(&a).unwrap(), b"one");
    assert_eq!(std::fs::read(&b).unwrap(), b"two");
    let plain = a.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!(plain.len(), "benchmark.json.bad-".len() + 15, "{plain}");
}

/// QA-058 / QA-187: a rename that always fails leaves the original, writes one copy, and a
/// second try adds none.
#[test]
fn a_failed_rename_copies_once() {
    let dir = TempDir::new("json-aside-copy");
    let p = dir.join("tasks.json");
    std::fs::write(&p, b"damaged").unwrap();
    let refuse = |_: &Path, _: &Path| -> std::io::Result<()> {
        Err(std::io::Error::other("held by another process"))
    };
    let (a, how) = move_or_copy_aside_with(&p, "corrupt", &refuse).unwrap();
    assert_eq!(how, Aside::Copied);
    assert_eq!(how.verb(), "copied to");
    assert_eq!(std::fs::read(&p).unwrap(), b"damaged", "the original stays");
    assert_eq!(std::fs::read(&a).unwrap(), b"damaged");
    let (b, how) = move_or_copy_aside_with(&p, "corrupt", &refuse).unwrap();
    assert_eq!((b.clone(), how), (a.clone(), Aside::AlreadyCopied));
    assert_eq!(listed(&p, "corrupt"), [a]);
    // Other bytes are another copy.
    std::fs::write(&p, b"damaged again").unwrap();
    let (c, how) = move_or_copy_aside_with(&p, "corrupt", &refuse).unwrap();
    assert_eq!(how, Aside::Copied);
    assert_eq!(std::fs::read(&c).unwrap(), b"damaged again");
    assert_eq!(listed(&p, "corrupt").len(), 2);
    // No temporary file is left.
    assert!(
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .all(|e| !crate::fsx::is_temp_name(&e.file_name().to_string_lossy()))
    );
}

#[test]
fn keep_copy_and_copy_aside_dedupe_by_content_per_tag() {
    let dir = TempDir::new("json-aside-keep");
    let p = dir.join("runs.json");
    std::fs::write(&p, b"whole file").unwrap();
    let (a, new) = keep_copy(&p, b"[{\"id\":\"x\"}]", "corrupt").unwrap();
    assert!(new);
    let (b, new) = keep_copy(&p, b"[{\"id\":\"x\"}]", "corrupt").unwrap();
    assert!(!new);
    assert_eq!(a, b);
    // The whole file is other bytes: a copy of its own; then deduplicated.
    let (c, new) = copy_aside(&p, "corrupt").unwrap();
    assert!(new);
    assert_eq!(std::fs::read(&c).unwrap(), b"whole file");
    assert!(!copy_aside(&p, "corrupt").unwrap().1);
    // Another tag never matches this one's asides.
    assert!(copy_aside(&p, "bad").unwrap().1);
    assert_eq!(listed(&p, "corrupt").len(), 2);
    assert_eq!(listed(&p, "bad").len(), 1);
    assert!(p.is_file(), "copying never moves the file");
}

#[test]
fn same_content_compares_every_byte() {
    let dir = TempDir::new("json-aside-same");
    let a = dir.join("a");
    let b = dir.join("b");
    let big: Vec<u8> = (0..20_000u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(&a, &big).unwrap();
    std::fs::write(&b, &big).unwrap();
    assert!(same_file_content(&a, &b));
    let mut other = big.clone();
    *other.last_mut().unwrap() ^= 1;
    std::fs::write(&b, &other).unwrap();
    assert!(!same_file_content(&a, &b));
    std::fs::write(&b, &big[..100]).unwrap();
    assert!(!same_file_content(&a, &b));
    assert!(!same_file_content(&a, &dir.join("missing")));
}
