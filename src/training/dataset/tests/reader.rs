//! Tests of what the reader does with a file or folder it cannot read, or not as text: never the same
//! as with one that is not there. And of what [`write`] puts on the disk.

use super::*;
use crate::collect::layout;
use crate::test_dirs::TempDir;

const BOX: &str = "0 0.5 0.5 0.2 0.4\n";

/// A flat export of three images, `a.jpg` to `c.jpg`, each with a person.
fn three(tag: &str) -> TempDir {
    let t = TempDir::new(tag);
    flat_export(
        &t,
        &["person", "car"],
        &[
            ("a.jpg", BOX, &[]),
            ("b.jpg", BOX, &[]),
            ("c.jpg", BOX, &[]),
        ],
    );
    t
}

fn split_of(s: &Source, name: &str) -> SplitHint {
    let f = s.frames.iter().find(|f| file_name(&f.image) == name);
    f.unwrap().split
}

/// The error of reading `dir`, which must name `file`.
#[track_caller]
fn stops_at(dir: &Path, file: &str) -> String {
    let e = format!("{:#}", read_export(dir).unwrap_err());
    assert!(e.contains(file), "{file}: {e}");
    e
}

/// A list nobody can read held nothing out: the images it names were trained on.
#[test]
fn a_held_out_list_that_cannot_be_read_stops_the_read() {
    let t = three("reader-heldout");
    // Not read in its place either.
    std::fs::write(t.join("test.txt"), "c.jpg\n").unwrap();
    let list = t.join("heldout.txt");
    // What `>` writes in Windows PowerShell 5.1, and the same without its mark.
    for mark in ["\u{feff}", ""] {
        let utf16: Vec<u8> = format!("{mark}a.jpg\r\n")
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        std::fs::write(&list, utf16).unwrap();
        let e = stops_at(&t, "heldout.txt");
        assert!(
            e.contains("UTF-8") && e.contains("the list of held-out images"),
            "{e}"
        );
    }
    // Windows-1252: no zero character gives it away.
    std::fs::write(&list, b"caf\xe9.jpg\n").unwrap();
    let e = stops_at(&t, "heldout.txt");
    assert!(e.contains("UTF-8"), "{e}");
    std::fs::remove_file(&list).unwrap();
    // The read fails, and not with "not found".
    std::fs::create_dir(&list).unwrap();
    stops_at(&t, "heldout.txt");
    std::fs::remove_dir(&list).unwrap();
    let s = read_export(&t).unwrap();
    assert_eq!(split_of(&s, "c.jpg"), SplitHint::Heldout, "test.txt alone");
}

#[test]
fn a_byte_order_mark_is_no_part_of_the_first_held_out_name() {
    let t = three("reader-mark");
    std::fs::write(t.join("heldout.txt"), "\u{feff}a.jpg\r\nimages/b.jpg\r\n").unwrap();
    let s = read_export(&t).unwrap();
    assert_eq!(split_of(&s, "a.jpg"), SplitHint::Heldout);
    assert_eq!(split_of(&s, "b.jpg"), SplitHint::Heldout);
    assert_eq!(split_of(&s, "c.jpg"), SplitHint::Train);
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
}

#[test]
fn listed_names_that_are_no_image_are_counted_in_a_warning() {
    let t = three("reader-names");
    std::fs::write(t.join("heldout.txt"), "a\nb.png\nc.jpg\n").unwrap();
    let s = read_export(&t).unwrap();
    assert_eq!(split_of(&s, "c.jpg"), SplitHint::Heldout);
    let [w] = s.warnings.as_slice() else {
        panic!("{:?}", s.warnings);
    };
    assert!(
        w.contains("2 of the 3 image(s)") && w.contains("heldout.txt"),
        "{w}"
    );
}

/// The mark made a second class, "person" with an invisible character before it.
#[test]
fn a_byte_order_mark_is_no_part_of_the_first_class() {
    let t = TempDir::new("reader-classes");
    std::fs::write(t.join("data.yaml"), "\u{feff}names: [person, car]\nnc: 2\n").unwrap();
    assert_eq!(read_classes(&t).unwrap(), ["person", "car"]);
    std::fs::write(t.join("classes.txt"), "\u{feff}person\r\ncar\r\n").unwrap();
    assert_eq!(read_classes(&t).unwrap(), ["person", "car"]);
}

#[test]
fn a_label_file_with_a_byte_order_mark_reads() {
    let t = three("reader-label-mark");
    std::fs::write(t.join("labels/a.txt"), format!("\u{feff}{BOX}")).unwrap();
    let s = read_export(&t).unwrap();
    assert!(s.frames.iter().all(|f| f.boxes.len() == 1));
}

/// Without `export.json` a missing label file is a frame without objects; with one that cannot be
/// read nobody knows.
#[test]
fn an_export_record_that_cannot_be_read_stops_the_read() {
    let t = three("reader-record");
    std::fs::remove_file(t.join("labels/a.txt")).unwrap();
    let record = t.join("export.json");
    std::fs::create_dir(&record).unwrap();
    stops_at(&t, "export.json");
    std::fs::remove_dir(&record).unwrap();
    // A damaged one counts as our own: the label file was lost.
    std::fs::write(&record, b"{\"formats\":[\"coco\"],\"x\":\"\xff\"}").unwrap();
    let e = stops_at(&t, "a.txt");
    assert!(e.contains("is missing"), "{e}");
    std::fs::write(t.join("labels/a.txt"), BOX).unwrap();
    assert_eq!(read_export(&t).unwrap().frames.len(), 3, "none is missing");
}

/// Without its tags the split goes frame by frame, so the run has to say that it has none.
#[test]
fn a_manifest_that_is_none_is_a_warning_and_one_that_cannot_be_read_an_error() {
    let t = three("reader-manifest");
    let manifest = t.join("manifest.json");
    for text in [
        b"s3cr3t".as_slice(),
        b"{\"images\": [], \"id\": \"s3cr3t\xff\"}",
    ] {
        std::fs::write(&manifest, text).unwrap();
        let s = read_export(&t).unwrap();
        let [w] = s.warnings.as_slice() else {
            panic!("{:?}", s.warnings);
        };
        assert!(
            w.contains("manifest.json") && !w.contains("s3cr3t"),
            "names the file, never quotes it: {w}"
        );
    }
    std::fs::remove_file(&manifest).unwrap();
    std::fs::create_dir(&manifest).unwrap();
    stops_at(&t, "manifest.json");
}

/// The notes only rank and mark frames.
#[test]
fn notes_that_cannot_be_read_are_a_warning_each() {
    let t = three("reader-notes");
    for f in [FRAMES_FILE, HARD_NEGATIVES_FILE] {
        std::fs::create_dir(t.join(f)).unwrap();
    }
    let s = read_export(&t).unwrap();
    assert!(!s.notes_known);
    let [frames, rejected] = s.warnings.as_slice() else {
        panic!("{:?}", s.warnings);
    };
    assert!(frames.contains(FRAMES_FILE), "{frames}");
    assert!(rejected.contains(HARD_NEGATIVES_FILE), "{rejected}");
}

/// The images after the break were left out without a word.
#[test]
fn an_image_folder_that_cannot_be_listed_to_its_end_stops_the_read() {
    let t = three("reader-listing");
    let broken = layout::break_off(&t.join("images"), 1);
    stops_at(&t, "images");
    drop(broken);
    assert_eq!(read_export(&t).unwrap().frames.len(), 3);
}

/// `test.txt` beside `test.jpg` is that image's label file, not a list of held-out images; and the
/// file beside an image that cannot be read is no missing one.
#[test]
fn labels_beside_the_images_are_read_and_are_no_list() {
    let t = TempDir::new("reader-beside");
    std::fs::write(t.join("classes.txt"), "person\n").unwrap();
    for name in ["a", "test"] {
        jpg(&t.join(format!("{name}.jpg")), 64, 48);
        std::fs::write(t.join(format!("{name}.txt")), BOX).unwrap();
    }
    let s = read_export(&t).unwrap();
    assert_eq!(s.frames.len(), 2);
    for f in &s.frames {
        assert_eq!((f.boxes.len(), f.split), (1, SplitHint::None), "{f:?}");
    }
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
    // With its label file in `labels/`, `test.txt` is a list again.
    std::fs::create_dir(t.join("labels")).unwrap();
    std::fs::write(t.join("labels/test.txt"), BOX).unwrap();
    std::fs::write(t.join("test.txt"), "a.jpg\n").unwrap();
    let s = read_export(&t).unwrap();
    assert_eq!(split_of(&s, "a.jpg"), SplitHint::Heldout);
    assert_eq!(split_of(&s, "test.jpg"), SplitHint::Train);
    assert!(s.frames.iter().all(|f| f.boxes.len() == 1));

    std::fs::remove_file(t.join("a.txt")).unwrap();
    std::fs::create_dir(t.join("a.txt")).unwrap();
    let e = stops_at(&t, "a.txt");
    assert!(e.contains("the objects of a.jpg are unknown"), "{e}");
}

/// An image named like the list, in `images/`: its label file is not beside the list.
#[test]
fn a_list_named_like_an_image_of_the_images_folder_is_a_list() {
    let t = three("reader-list-name");
    jpg(&t.join("images/test.jpg"), 64, 48);
    std::fs::write(t.join("test.txt"), "a.jpg\n").unwrap();
    let s = read_export(&t).unwrap();
    assert_eq!(split_of(&s, "a.jpg"), SplitHint::Heldout);
}

/// Nothing can be in a file.
#[test]
fn a_file_in_the_place_of_a_folder_holds_nothing() {
    let t = three("reader-no-folder");
    std::fs::remove_dir_all(t.join("labels")).unwrap();
    for f in ["labels", "benchmark"] {
        std::fs::write(t.join(f), "x").unwrap();
    }
    let s = read_export(&t).unwrap();
    assert!(s.frames.iter().all(|f| f.boxes.is_empty()));
    let [w] = s.warnings.as_slice() else {
        panic!("{:?}", s.warnings);
    };
    assert!(w.contains("3 image(s)"), "{w}");
}

/// Every label file in a folder whose link leads nowhere is "not found", and every image trained as
/// empty.
#[cfg(unix)]
#[test]
fn a_folder_whose_link_leads_nowhere_stops_the_read() {
    use std::os::unix::fs::symlink;
    let t = three("reader-dangling");
    std::fs::remove_dir_all(t.join("labels")).unwrap();
    for folder in ["labels", "benchmark"] {
        symlink(t.join("gone"), t.join(folder)).unwrap();
        let e = stops_at(&t, folder);
        assert!(e.contains("link whose target is gone"), "{e}");
        std::fs::remove_file(t.join(folder)).unwrap();
    }
    let t = TempDir::new("reader-dangling-split");
    split_export(&t, &["day.yard.2026-10-01.a"], &[]);
    std::fs::remove_dir_all(t.join("labels/train")).unwrap();
    symlink(t.join("gone"), t.join("labels/train")).unwrap();
    stops_at(&t, "labels/train");
    // The dataset folder itself: there, and it cannot be looked at.
    let own = t.join("loop");
    symlink(&own, &own).unwrap();
    let e = stops_at(&own, "loop");
    assert!(!e.contains("does not exist"), "{e}");
}

/// A link to itself cannot be looked at, and that is not "not found"; a link to nothing is "not
/// found", and yet something is there.
#[cfg(unix)]
#[test]
fn what_is_there_and_cannot_be_looked_at_stops_the_read() {
    use std::os::unix::fs::symlink;
    // The whole split of the held-out images.
    let t = TempDir::new("reader-split");
    split_export(&t, &["day.yard.2026-10-01.a"], &[]);
    let val = t.join("images/val");
    symlink(&val, &val).unwrap();
    stops_at(&t, "images/val");
    std::fs::remove_file(&val).unwrap();
    // One image of a split.
    let image = t.join("images/train/day.yard.2026-10-01.b.jpg");
    symlink(&image, &image).unwrap();
    stops_at(&t, "day.yard.2026-10-01.b.jpg");
    std::fs::remove_file(&image).unwrap();
    assert_eq!(read_export(&t).unwrap().frames.len(), 1);

    let t = three("reader-links");
    for f in ["heldout.txt", "classes.txt", "ignore.json", "labels/a.txt"] {
        let file = t.join(f);
        let _ = std::fs::remove_file(&file);
        symlink(t.join("gone"), &file).unwrap();
        stops_at(&t, f);
        std::fs::remove_file(&file).unwrap();
        std::fs::write(t.join("classes.txt"), "person\ncar\n").unwrap();
    }

    let m =
        Manifest::parse(r#"{"id": "p", "images": [{"file": "a.jpg", "objects": []}]}"#).unwrap();
    let t = TempDir::new("reader-public");
    assert!(read_public_set(&t, &m).unwrap().frames.is_empty());
    let none = read_public_set(&t.join("not-downloaded"), &m).unwrap();
    assert!(none.frames.is_empty());
    symlink(t.join("a.jpg"), t.join("a.jpg")).unwrap();
    let e = format!("{:#}", read_public_set(&t, &m).unwrap_err());
    assert!(e.contains("a.jpg"), "{e}");
}

/// An antivirus that holds the new file for a moment failed the whole assembly.
#[test]
fn a_downscaled_image_waits_for_its_name() {
    let t = TempDir::new("reader-rename");
    jpg(&t.join("a.jpg"), 300, 150);
    let size = prepare_image(&t.join("a.jpg"), &t.join("b.jpg"), 75).unwrap();
    assert_eq!(size, Some((150, 75)));
    assert_eq!(crate::fsx::watch::under(&t), ["rename b.jpg"]);
}

/// After a power cut an empty label file would read as "no objects". A run's own folder is made
/// again, so it is not synced.
#[test]
fn a_dataset_written_to_keep_is_on_the_disk() {
    let t = TempDir::new("reader-sync");
    std::fs::create_dir(t.join("export")).unwrap();
    camera_export(&t.join("export"));
    let s = [read_export(&t.join("export")).unwrap()];
    let o = Options::default();
    let p = plan(&s, &o).unwrap();
    write_reusing(&s, &p, &o, &t.join("run"), &[], &AtomicBool::new(false)).unwrap();
    write(&s, &p, &o, &t.join("kept")).unwrap();
    let synced = crate::fsx::watch::under(&t);
    let folder = |f: &str| synced.contains(&format!("folder {f}"));
    assert!(
        folder("kept/labels") && folder("kept/heldout/labels"),
        "{synced:?}"
    );
    assert!(!folder("run/labels"), "{synced:?}");
}
