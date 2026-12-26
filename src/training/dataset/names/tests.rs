//! Tests of the prepared images' names ([`super`]): the length limit, stems that must differ, and
//! the old spelling.

use super::*;

/// The flat name of a frame of a 64-byte camera with a 64-byte stem (the longest the
/// collector writes): 150 bytes, 153 with `s0-`.
fn longest() -> String {
    format!("night.{}.2026-11-01.{}.jpg", "c".repeat(64), "x".repeat(64))
}

#[test]
fn short_names_are_spelled_as_before() {
    let mut used = BTreeSet::new();
    let a = image_name(0, "day.my cam.2026-10-01.x.jpg", &mut used);
    assert_eq!(a.image, "s0-day.my_cam.2026-10-01.x.jpg");
    assert_eq!(a.label(), "s0-day.my_cam.2026-10-01.x.txt");
    // Taken twice: `-2` before the extension, as before.
    let b = image_name(0, "day.my cam.2026-10-01.x.jpg", &mut used);
    assert_eq!(b.image, "s0-day.my_cam.2026-10-01.x-2.jpg");
    assert_eq!(b.label(), "s0-day.my_cam.2026-10-01.x-2.txt");
    assert_eq!(
        image_name(12, "é.png", &mut used).image,
        "s12-_.png",
        "one _ per character"
    );
    for f in ["a.jpg", "day.cam.2026-10-01.x y.JPG", "noext"] {
        assert_eq!(spelling(3, f), legacy_spelling(3, f), "{f}");
    }
}

// N25: one label file per stem, and one file per name whatever its case (NTFS, APFS, exFAT).
#[test]
fn names_that_share_a_stem_or_differ_only_in_case_stay_distinct() {
    let mut used = BTreeSet::new();
    let mut name = |f: &str| image_name(0, f, &mut used).image;
    assert_eq!(name("IMG_1.jpg"), "s0-IMG_1.jpg");
    assert_eq!(name("img_1.jpg"), "s0-img_1-2.jpg");
    assert_eq!(name("Img_1.PNG"), "s0-Img_1-3.PNG");
    assert_eq!(name("a.jpg"), "s0-a.jpg");
    assert_eq!(name("a.png"), "s0-a-2.png");
    // Taken by an image of that very name.
    assert_eq!(name("b-2.jpg"), "s0-b-2.jpg");
    assert_eq!(name("b.jpg"), "s0-b.jpg");
    assert_eq!(name("B.png"), "s0-B-3.png");
}

// QA-040: the cut keeps the extension; the label is the image's own stem.
#[test]
fn a_long_name_keeps_its_extension_and_its_label_stem() {
    let flat = longest();
    assert_eq!(flat.len(), 150);
    let n = image_name(0, &flat, &mut BTreeSet::new());
    assert_eq!(n.image.len(), MAX_NAME_BYTES);
    assert!(n.image.ends_with(".jpg"), "{}", n.image);
    assert_eq!(format!("{}.jpg", n.stem), n.image);
    assert_eq!(n.label(), format!("{}.txt", n.stem));
    assert!(flat.starts_with(n.stem.strip_prefix("s0-").unwrap()));
}

// QA-040 (verifier extra): two frames sharing their first 117 bytes get distinct image and
// label names, both with the real extension, both within the limit.
#[test]
fn names_sharing_their_first_117_bytes_stay_distinct() {
    let a = longest();
    let b = a.replace("xxx.jpg", "xxy.jpg");
    assert_eq!(a.get(..117), b.get(..117));
    let mut used = BTreeSet::new();
    let na = image_name(0, &a, &mut used);
    let nb = image_name(0, &b, &mut used);
    assert_ne!(na.image, nb.image);
    assert_ne!(na.label(), nb.label());
    for n in [&na, &nb] {
        assert!(
            n.image.ends_with(".jpg") && n.image.len() <= MAX_NAME_BYTES,
            "{n:?}"
        );
    }
    assert!(nb.image.ends_with("-2.jpg"), "{}", nb.image);
    // A tenth, with a two-digit suffix, still fits.
    for _ in 0..8 {
        image_name(0, &a, &mut used);
    }
    let n10 = image_name(0, &a, &mut used);
    assert!(n10.image.ends_with("-11.jpg"), "{}", n10.image);
    assert_eq!(n10.image.len(), MAX_NAME_BYTES);
}

// QA-136: the parse of the prefix is the writer's inverse.
#[test]
fn split_source_reads_back_what_image_name_wrote() {
    for (i, f) in [
        (0, "a.jpg".to_string()),
        (12, longest()),
        (7, "x y.png".into()),
    ] {
        let n = image_name(i, &f, &mut BTreeSet::new());
        let (s, rest) = split_source(&n.image).unwrap();
        assert_eq!(s, i);
        assert_eq!(format!("s{i}-{rest}"), n.image);
    }
    assert_eq!(split_source("s12-a.jpg"), Some((12, "a.jpg")));
    assert_eq!(split_source("sun.jpg"), None);
    assert_eq!(split_source("s-a.jpg"), None);
    assert_eq!(split_source("sx1-a.jpg"), None);
    assert_eq!(split_source("frame_17.jpg"), None);
}

// QA-136: the old writer's spelling, pinned as a literal; the source index is the real one
// (the refine check used to cut with `s0-` whatever the source).
#[test]
fn legacy_spelling_is_the_old_whole_name_cut() {
    let flat = longest();
    let old = format!("s0-night.{}.2026-11-01.{}", "c".repeat(64), "x".repeat(35));
    assert_eq!(old.len(), 120);
    assert_eq!(legacy_spelling(0, &flat), old);
    assert!(!old.ends_with(".jpg"));
    // Source 10: one byte more of prefix, one byte less of the name.
    let ten = legacy_spelling(10, &flat);
    assert_eq!(ten.len(), 120);
    assert_eq!(ten.strip_prefix("s10-").unwrap(), &old[3..119]);
    assert_ne!(legacy_spelling(10, &flat), spelling(10, &flat));
}
