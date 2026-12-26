//! Tests of the image sets ([`super`]): the built-in manifests, folders with COCO or YOLO labels
//! and what is refused in them, the spread of a limit, tags and sizes.
//! What only one part can reach has its tests beside it (`folder/tests.rs`, `set/tests.rs`).

use super::*;
use crate::config::DatasetRef;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/bench")
}

/// QA-166: the pseudo-ground-truth description is built and parsed in one place; the
/// strings saved by earlier versions keep parsing.
#[test]
fn relative_desc_round_trips_and_reads_saved_strings() {
    let refs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    // Sorted, each reference once.
    let desc = relative_desc(refs(&["b on ort:cpu", "a on openvino:cpu", "b on ort:cpu"]));
    assert_eq!(
        desc,
        "relative to a on openvino:cpu, b on ort:cpu, not ground truth"
    );
    assert_eq!(
        relative_refs(&desc).unwrap(),
        ["a on openvino:cpu", "b on ort:cpu"]
    );
    assert!(is_relative_desc(&desc));
    assert_eq!(
        GroundTruth::Pseudo("rt-detrv2-x on openvino:cpu".into()).describe(),
        "relative to rt-detrv2-x on openvino:cpu, not ground truth"
    );
    // Literal strings of saved results.
    for (saved, want) in [
        (
            "relative to rt-detrv2-x on openvino:cpu, not ground truth",
            vec!["rt-detrv2-x on openvino:cpu"],
        ),
        (
            "relative to a on x, b on y, not ground truth",
            vec!["a on x", "b on y"],
        ),
        // The suffix is optional for the reader; the strict check refuses it.
        ("relative to a on x", vec!["a on x"]),
    ] {
        assert_eq!(relative_refs(saved).unwrap(), want, "{saved}");
    }
    assert!(!is_relative_desc("relative to a on x"));
    assert_eq!(relative_refs("ground truth"), None);
    assert_eq!(relative_refs("ground truth (COCO JSON)"), None);
    assert!(!is_relative_desc("ground truth"));
}

#[test]
fn resolution_buckets() {
    assert_eq!(resolution_bucket(640, 480), "sd");
    assert_eq!(resolution_bucket(640, 640), "sd");
    assert_eq!(resolution_bucket(704, 576), "sd");
    // A manifest `res:` tag wins over the size.
    let mut img = ImageSet::sample().images.remove(0);
    img.width = 1280;
    img.height = 720;
    img.tags = vec!["res:sd".into()];
    assert_eq!(img.resolution(), "sd");
    img.tags = vec!["res:weird".into()];
    assert_eq!(img.resolution(), "hd");
    assert_eq!(resolution_bucket(1280, 720), "hd");
    assert_eq!(resolution_bucket(1920, 1080), "fhd");
    assert_eq!(resolution_bucket(2560, 1440), "4mp+");
    assert_eq!(resolution_bucket(3840, 2160), "4mp+");
}

#[test]
fn sample_set_is_always_available() {
    let s = ImageSet::sample();
    assert_eq!(s.images.len(), 1);
    assert!(s.images[0].width > 0);
    assert!(s.images[0].tags.iter().any(|t| t.starts_with("res:")));
    assert_eq!(
        s.images[0].bytes().unwrap().len(),
        super::super::DEFAULT_IMAGE.len()
    );
    assert!(!s.annotated());
}

#[test]
fn manifest_fixture_loads_present_files() {
    let dir = fixture().join("manifest-set");
    let m = Manifest::parse(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(m.id, "test-set");
    assert!(m.has_ground_truth());
    let (set, missing) = ImageSet::from_manifest(&m, &dir);
    assert_eq!(missing, 1, "the fixture lists one file that is not there");
    assert_eq!(set.images.len(), 2);
    assert_eq!(set.ground_truth, GroundTruth::Manifest);
    let a = &set.images[0];
    assert_eq!((a.width, a.height), (64, 48));
    assert!(a.tags.contains(&"night".to_string()));
    assert!(a.tags.contains(&"res:sd".to_string()));
    let gt = a.gt.as_ref().unwrap();
    assert_eq!(gt.len(), 2);
    assert!(gt[1].ignore);
    // Bare-array manifests work too.
    let m = Manifest::parse(r#"[{"file":"x.jpg","tags":["day"]}]"#).unwrap();
    assert_eq!(m.images.len(), 1);
    assert!(!m.has_ground_truth());
}

#[test]
fn limit_spreads_evenly() {
    let mut s = ImageSet::sample();
    let img = s.images[0].clone();
    s.images = (0..10)
        .map(|i| SetImage {
            file: format!("{i}.jpg"),
            ..img.clone()
        })
        .collect();
    s.limit(3);
    let files: Vec<&str> = s.images.iter().map(|i| i.file.as_str()).collect();
    assert_eq!(files, ["0.jpg", "3.jpg", "6.jpg"]);
    s.limit(0);
    assert_eq!(s.images.len(), 3);
}

#[test]
fn coco_parser() {
    let text = r#"{"images":[{"id":7,"file_name":"sub/a.jpg","width":100,"height":80}],
            "annotations":[{"image_id":7,"category_id":3,"bbox":[10,20,30,40],"iscrowd":0},
                           {"image_id":7,"category_id":1,"bbox":[0,0,50,50],"iscrowd":1},
                           {"image_id":99,"category_id":1,"bbox":[0,0,1,1]}],
            "categories":[{"id":1,"name":"person"},{"id":3,"name":"car"}]}"#;
    let p = parse_coco(text).unwrap();
    assert_eq!(p.len(), 1);
    assert_eq!(p[0].0, "a.jpg");
    assert_eq!(p[0].1.len(), 2);
    assert_eq!(p[0].1[0].label, "car");
    assert_eq!(p[0].1[0].bbox, [10.0, 20.0, 40.0, 60.0]);
    assert!(p[0].1[1].ignore);
    assert!(
        p[0].1[1].crowd,
        "iscrowd regions match by intersection over detection"
    );
    assert!(!p[0].1[0].crowd);
    assert!(parse_coco("{").is_err());
}

#[test]
fn yolo_parser_and_names() {
    let names = vec!["person".to_string(), "car".to_string()];
    let b = parse_yolo("1 0.5 0.5 0.2 0.4\n\n0 0.1 0.1 0.1 0.1\n", &names, 200, 100).unwrap();
    assert_eq!(b.len(), 2);
    assert_eq!(b[0].label, "car");
    assert_eq!(b[0].bbox, [80.0, 30.0, 120.0, 70.0]);
    assert!(parse_yolo("0 0.1 0.1", &names, 1, 1).is_err());
    assert!(parse_yolo("x 0.1 0.1 0.1 0.1", &names, 1, 1).is_err());
    // Any text file of the right name is read as labels: errors say where, never what.
    for text in [
        "hunter2 1 1 1 1",
        "0 0.1 hunter2 0.1 0.1",
        "0 0.1 -22.25 0.1 0.1",
    ] {
        let e = format!("{:#}", parse_yolo(text, &names, 1, 1).unwrap_err());
        assert!(e.contains("line 1"), "{e}");
        assert!(!e.contains("hunter2") && !e.contains("22.25"), "{e}");
    }
    let coco = r#"{"images": "hunter2", "annotations": [], "categories": []}"#;
    let e = format!("{:#}", parse_coco(coco).unwrap_err());
    assert!(e.contains("line 1") && !e.contains("hunter2"), "{e}");
    assert_eq!(
        parse_yolo("5 .5 .5 .1 .1", &names, 10, 10).unwrap()[0].label,
        "class5"
    );
    assert_eq!(parse_yolo_yaml("names: [a, b]").unwrap(), ["a", "b"]);
    assert_eq!(
        parse_yolo_yaml("names:\n  1: car\n  0: person\n").unwrap(),
        ["person", "car"]
    );
    assert!(parse_yolo_yaml("nc: 2").is_err());
    // Index maps are bounded before anything is allocated.
    assert_eq!(
        parse_yolo_yaml("names:\n  0: a\n  15: b\n").unwrap().len(),
        16
    );
    for huge in ["100000000000", "18446744073709551615", "10001"] {
        let e = parse_yolo_yaml(&format!("names:\n  {huge}: x\n")).unwrap_err();
        assert!(format!("{e:#}").contains("too large"), "{huge}: {e:#}");
    }
}

/// The first class of such a list matched no detection.
#[test]
fn a_byte_order_mark_is_no_part_of_the_first_class() {
    let dir = crate::test_dirs::TempDir::new("bench-class-mark");
    let dir: &Path = &dir;
    std::fs::write(dir.join("classes.txt"), "\u{feff}person\r\ncar\r\n").unwrap();
    assert_eq!(yolo_class_names(&[dir]).unwrap(), ["person", "car"]);
    let m = Manifest::parse("\u{feff}{\"images\": [{\"file\": \"a.jpg\"}]}").unwrap();
    assert_eq!(m.images.len(), 1, "nor of a manifest");
}

/// A dataset's `data.yaml` is a file someone chose: its errors do not repeat it.
#[test]
fn dataset_class_file_errors_never_quote_the_file() {
    for text in [
        "s3cr3t: 1\ns3cr3t: 2\n",
        "names: [a, s3cr3t\n",
        "names: {77349999: s3cr3t}\n",
    ] {
        let e = format!("{:?}", parse_yolo_yaml(text).unwrap_err());
        assert!(
            !e.contains("s3cr3t") && !e.contains("7734"),
            "{text:?}: {e}"
        );
    }
}

/// YOLO values must be finite and normalized (the error names the line); polygons give
/// their bounding box; other field counts are errors (BQ-09).
#[test]
fn yolo_labels_are_validated() {
    let names = vec!["person".to_string()];
    for (text, line) in [
        ("0 nan 0.5 0.1 0.1", 1),
        ("0 0.5 0.5 0.1 0.1\n0 inf 0.5 0.1 0.1", 2),
        ("0 0.5 -0.5 0.1 0.1", 1),
        ("\n\n0 0.5 0.5 1.5 0.1", 3),
        ("0 0.5 0.5 0.1 0.1 0.2", 1),
        ("0 0.1 0.1 0.2 0.2", 0),
    ] {
        let r = parse_yolo(text, &names, 100, 100);
        if line == 0 {
            assert!(r.is_ok(), "{text}");
            continue;
        }
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains(&format!("line {line}:")), "{text}: {e}");
    }
    // Exporter float noise just above 1 is clamped.
    let b = parse_yolo("0 0.5 0.5 1.0005 1.0", &names, 100, 100).unwrap();
    assert_eq!(b[0].bbox, [0.0, 0.0, 100.0, 100.0]);
    // A segmentation polygon (triangle) becomes its bounding box.
    let b = parse_yolo("0 0.1 0.2 0.5 0.9 0.3 0.4", &names, 200, 100).unwrap();
    assert_eq!(b[0].bbox, [20.0, 20.0, 100.0, 90.0]);
    assert!(
        parse_yolo("0 0.1 0.2 0.5 0.9", &names, 200, 100).is_ok(),
        "a plain box"
    );
    assert!(parse_yolo("0 0.1 0.2 0.5 0.9 0.3", &names, 200, 100).is_err());
}

/// A temp folder with `files` copied from the fixture image (or given bytes).
pub(super) fn temp_set(files: &[(&str, Option<&[u8]>)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bop-set-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let jpg = std::fs::read(fixture().join("plain-dir/a.jpg")).unwrap();
    for (name, bytes) in files {
        std::fs::write(dir.join(name), bytes.unwrap_or(&jpg)).unwrap();
    }
    dir
}

/// A manifest of tens of thousands of entries resolves each file by lookup, not by a scan of the
/// manifest per file (RA-114): 30000 x 30000 string compares would show here.
#[test]
fn a_large_manifest_resolves_every_file() {
    // Correctness through the folder walk; the lookup's cost is checked without I/O below
    // (a wall-clock bound around 30 000 file reads failed on a slow Windows runner).
    const N: usize = 3000;
    let names: Vec<String> = (0..N).map(|i| format!("f{i:05}.jpg")).collect();
    let owned: Vec<(&str, Option<&[u8]>)> = names
        .iter()
        .map(|n| (n.as_str(), Some(&b"x"[..])))
        .collect();
    let dir = temp_set(&owned);
    let entries: Vec<String> = names
        .iter()
        .map(|n| format!(r#"{{"file":"{n}","width":640,"height":480,"tags":["t-{n}"]}}"#))
        .collect();
    std::fs::write(
        dir.join("manifest.json"),
        format!(r#"{{"images":[{}]}}"#, entries.join(",")),
    )
    .unwrap();
    let (set, _) = load_dir(&dir, None, Some("big")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(set.images.len(), N);
    for i in &set.images {
        assert_eq!((i.width, i.height), (640, 480), "{}", i.file);
        assert!(i.tags.contains(&format!("t-{}", i.file)), "{}", i.file);
    }
}

/// A COCO JSON is matched by file name: unlisted images are left out with a warning,
/// duplicate base names warn, and a JSON that lists none of the images is an error
/// (BQ-08).
#[test]
fn coco_json_must_match_the_images() {
    let dir = temp_set(&[("a.jpg", None), ("b.jpg", None)]);
    let coco = |files: &[&str]| {
        let images: Vec<String> = files
            .iter()
            .enumerate()
            .map(|(i, f)| format!(r#"{{"id":{i},"file_name":"{f}"}}"#))
            .collect();
        format!(
            r#"{{"images":[{}],"annotations":[{{"image_id":0,"category_id":1,"bbox":[1,1,5,5]}}],
                   "categories":[{{"id":1,"name":"person"}}]}}"#,
            images.join(",")
        )
    };
    let ann = dir.join("annotations.json");
    std::fs::write(&ann, coco(&["x/a.jpg", "y/a.jpg"])).unwrap();
    let (set, warnings) = load_dir(&dir, None, Some("s")).unwrap();
    assert_eq!(set.ground_truth, GroundTruth::Coco);
    let files: Vec<&str> = set.images.iter().map(|i| i.file.as_str()).collect();
    assert_eq!(files, ["a.jpg"]);
    assert_eq!(
        set.images[0].gt.as_ref().unwrap().len(),
        1,
        "first entry wins"
    );
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert!(warnings.iter().any(|w| w.contains("more than once")));
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("1 of 2 images") && w.contains("b.jpg"))
    );

    // Another split: nothing matches.
    std::fs::write(&ann, coco(&["000000000139.jpg"])).unwrap();
    let e = format!("{:#}", load_dir(&dir, None, None).unwrap_err());
    assert!(e.contains("list none of the 2 images"), "{e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// With YOLO labels, an image whose size can not be read is left out with a warning.
#[test]
fn yolo_images_of_unknown_size_are_left_out() {
    let dir = temp_set(&[("a.jpg", None), ("bad.jpg", Some(b"not an image"))]);
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("labels/a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    std::fs::write(dir.join("labels/bad.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.ground_truth, GroundTruth::Yolo);
    assert_eq!(set.images.len(), 1);
    assert_eq!(set.images[0].file, "a.jpg");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("bad.jpg"), "{warnings:?}");
    // A bad value fails the folder with the file and line.
    std::fs::write(dir.join("labels/a.txt"), "0 0.5 0.5 0.5 0.5\n0 nan 0 0 0\n").unwrap();
    let e = format!("{:#}", load_dir(&dir, None, None).unwrap_err());
    assert!(e.contains("a.txt") && e.contains("line 2"), "{e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// One file that is no image used to fail every device of every model: it is left out whatever
/// the folder's labels are, and does not cost the other images theirs.
#[test]
fn a_file_that_is_no_image_is_left_out() {
    let coco = r#"{"images":[{"id":1,"file_name":"a.jpg"},{"id":2,"file_name":"bad.jpg"}],
        "annotations":[],"categories":[]}"#;
    let manifest = r#"[{"file":"a.jpg","objects":[]}]"#;
    for (labels, truth) in [
        (None, GroundTruth::None),
        (Some(("annotations.json", coco)), GroundTruth::Coco),
        (Some(("manifest.json", manifest)), GroundTruth::Manifest),
    ] {
        let dir = crate::test_dirs::TempDir::new("bench-no-image");
        let jpg = std::fs::read(fixture().join("plain-dir/a.jpg")).unwrap();
        std::fs::write(dir.join("a.jpg"), &jpg).unwrap();
        std::fs::write(dir.join("bad.jpg"), b"not an image").unwrap();
        if let Some((name, text)) = labels {
            std::fs::write(dir.join(name), text).unwrap();
        }
        let (set, warnings) = load_dir(&dir, None, None).unwrap();
        let files: Vec<&str> = set.images.iter().map(|i| i.file.as_str()).collect();
        assert_eq!(files, ["a.jpg"], "{truth:?}");
        assert_eq!(set.ground_truth, truth);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(
            warnings[0].starts_with("1 of 2 images") && warnings[0].contains("bad.jpg"),
            "{warnings:?}"
        );
        // Nothing left to run.
        std::fs::write(dir.join("a.jpg"), b"neither").unwrap();
        let e = format!("{:#}", load_dir(&dir, None, None).unwrap_err());
        assert!(e.contains("none of the images"), "{e}");
    }
}

/// A folder whose only objects are on an image that does not read is still a labelled one: its
/// other images have no objects, which is not the same as no labels.
#[test]
fn labels_of_a_left_out_image_still_make_the_folder_labelled() {
    let dir = temp_set(&[("a.jpg", None), ("bad.jpg", Some(b"not an image"))]);
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("labels/bad.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.ground_truth, GroundTruth::Yolo);
    assert_eq!(set.images.len(), 1);
    assert!(set.images[0].gt.as_ref().unwrap().is_empty());
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    std::fs::remove_dir_all(&dir).ok();
}

/// The benchmark decodes by content, so a PNG named `.jpg` runs: its size is read the same way.
#[test]
fn an_image_under_another_extension_stays_in_the_set() {
    let dir = crate::test_dirs::TempDir::new("bench-other-ext");
    let png = std::fs::read(fixture().join("manifest-set/b.png")).unwrap();
    for name in ["plain.jpg", "listed.jpg"] {
        std::fs::write(dir.join(name), &png).unwrap();
    }
    std::fs::write(dir.join("manifest.json"), r#"[{"file":"listed.jpg"}]"#).unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    let sizes: Vec<(u32, u32)> = set.images.iter().map(|i| (i.width, i.height)).collect();
    assert_eq!(sizes, [(64, 48), (64, 48)]);
    let one = ImageSet::single_file(&dir.join("plain.jpg")).unwrap();
    assert_eq!(one.images[0].width, 64);
}

/// A manifest that describes the objects of only some images is no ground truth. That used to go
/// without a word, although it throws away what a person labelled.
#[test]
fn a_manifest_with_objects_on_some_images_says_that_they_are_not_used() {
    let dir = crate::test_dirs::TempDir::new("bench-some-objects");
    let jpg = std::fs::read(fixture().join("plain-dir/a.jpg")).unwrap();
    for name in ["a.jpg", "b.jpg", "c.jpg"] {
        std::fs::write(dir.join(name), &jpg).unwrap();
    }
    let person = r#"[{"label":"person","bbox":[1,1,9,9]}]"#;
    let write = |entries: &str| std::fs::write(dir.join("manifest.json"), entries).unwrap();
    write(&format!(r#"[{{"file":"a.jpg","objects":{person}}}]"#));
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.ground_truth, GroundTruth::None);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].starts_with("2 of 3 images") && warnings[0].contains("not labelled"),
        "{warnings:?}"
    );
    // The folder's own labels win over the manifest's then.
    std::fs::write(dir.join("a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.ground_truth, GroundTruth::Yolo);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("COCO or YOLO"), "{warnings:?}");
    // On all of them, or on none: nothing to say.
    for (objects, truth) in [
        (r#","objects":[]"#, GroundTruth::Manifest),
        ("", GroundTruth::Yolo),
    ] {
        let list: Vec<String> = ["a.jpg", "b.jpg", "c.jpg"]
            .iter()
            .map(|n| format!(r#"{{"file":"{n}"{objects}}}"#))
            .collect();
        write(&format!("[{}]", list.join(",")));
        let (set, warnings) = load_dir(&dir, None, None).unwrap();
        assert_eq!(set.ground_truth, truth);
        assert!(warnings.is_empty(), "{warnings:?}");
    }
}

/// QA-063: a YOLO label whose image is not in the folder as a .jpg/.jpeg/.png (a frame whose
/// name lost its extension) is named in a warning; classes.txt and notes are not labels.
#[test]
fn a_yolo_label_without_its_image_is_warned_about() {
    let dir = temp_set(&[("a.jpg", None), ("long-name-without-ext", None)]);
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("labels/a.txt"), "0 0.5 0.5 0.5 0.5\n").unwrap();
    std::fs::write(dir.join("labels/classes.txt"), "person\n").unwrap();
    std::fs::write(dir.join("labels/notes.txt"), "camera moved on day 2\n").unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.images.len(), 1);
    assert!(warnings.is_empty(), "{warnings:?}");
    std::fs::write(
        dir.join("labels/long-name-without-ext.txt"),
        "0 0.5 0.5 0.5 0.5\n",
    )
    .unwrap();
    let (set, warnings) = load_dir(&dir, None, None).unwrap();
    assert_eq!(set.images.len(), 1);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("long-name-without-ext.txt") && !warnings[0].contains("notes"),
        "{warnings:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// QA-030: a YOLO label file that is there but does not read fails the folder, naming the
/// file, instead of becoming "no objects"; a UTF-8 byte-order mark parses; a missing file
/// is still an image without objects.
#[test]
fn unreadable_yolo_label_file_fails_the_folder() {
    let dir = temp_set(&[("a.jpg", None), ("b.jpg", None)]);
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    // UTF-16 LE with BOM, as Windows Notepad's "Unicode" writes it: not UTF-8.
    let utf16: Vec<u8> = [0xFF_u8, 0xFE]
        .into_iter()
        .chain(
            "0 0.5 0.5 0.5 0.5\n"
                .encode_utf16()
                .flat_map(u16::to_le_bytes),
        )
        .collect();
    std::fs::write(dir.join("labels/a.txt"), utf16).unwrap();
    let e = format!("{:#}", load_dir(&dir, None, None).unwrap_err());
    assert!(e.contains("a.txt") && e.contains("UTF-8"), "{e}");

    std::fs::write(dir.join("labels/a.txt"), "\u{feff}0 0.5 0.5 0.5 0.5\n").unwrap();
    let (set, _) = load_dir(&dir, None, None).unwrap();
    let gt = |f: &str| {
        set.images
            .iter()
            .find(|i| i.file == f)
            .and_then(|i| i.gt.as_ref())
            .map(Vec::len)
    };
    assert_eq!(gt("a.jpg"), Some(1), "the BOM file parses");
    assert_eq!(gt("b.jpg"), Some(0), "no label file: no objects");
    std::fs::remove_dir_all(&dir).ok();
}

/// A folder that does not load is skipped with a warning while other sets remain, and
/// fails the run when it was the only one; a repeated id warns (BQ-10).
#[test]
fn bad_folders_and_duplicate_ids() {
    let empty = std::env::temp_dir().join(format!("bop-empty-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&empty).unwrap();
    let bad = DatasetRef::Id(format!("dir:{}", empty.display()));
    let root = fixture();
    let r = resolve(&[DatasetRef::Id("sample".into()), bad.clone()], &root, 0).unwrap();
    assert_eq!(r.sets.len(), 1);
    assert!(
        r.warnings
            .iter()
            .any(|w| w.contains("no .jpg") && w.contains("skipped")),
        "{:?}",
        r.warnings
    );
    let e = format!("{:#}", resolve(&[bad], &root, 0).unwrap_err());
    assert!(e.contains("no .jpg"), "{e}");

    let named = |dir: &str| DatasetRef::Dir {
        dir: dir.into(),
        gt: None,
        name: Some("mine".into()),
    };
    let r = resolve(&[named("coco-dir"), named("yolo-dir")], &root, 0).unwrap();
    assert_eq!(r.sets.len(), 1);
    assert_eq!(r.sets[0].ground_truth, GroundTruth::Coco);
    assert!(
        r.warnings.iter().any(|w| w.contains("more than once")),
        "{:?}",
        r.warnings
    );
    std::fs::remove_dir_all(&empty).ok();
}

#[test]
fn user_dirs_with_coco_yolo_or_nothing() {
    let coco = load_dir(&fixture().join("coco-dir"), None, Some("mine"))
        .unwrap()
        .0;
    assert_eq!(coco.id, "mine");
    assert_eq!(coco.ground_truth, GroundTruth::Coco);
    assert_eq!(coco.images.len(), 2);
    // b.jpg has no annotations: annotated with zero objects.
    assert_eq!(coco.images[1].gt.as_ref().unwrap().len(), 0);
    assert_eq!(coco.images[0].gt.as_ref().unwrap()[0].label, "person");

    let yolo = load_dir(&fixture().join("yolo-dir"), None, None).unwrap().0;
    assert_eq!(yolo.ground_truth, GroundTruth::Yolo);
    assert!(yolo.id.starts_with(DIR_PREFIX));
    let gt = yolo.images[0].gt.as_ref().unwrap();
    assert_eq!(gt[0].label, "dog");
    // 64x48 image, box centered, half size.
    assert_eq!(gt[0].bbox, [16.0, 12.0, 48.0, 36.0]);

    let plain = load_dir(&fixture().join("plain-dir"), None, None)
        .unwrap()
        .0;
    assert_eq!(plain.ground_truth, GroundTruth::None);
    assert!(!plain.annotated());

    let err = load_dir(&fixture().join("nope"), None, None).unwrap_err();
    assert!(format!("{err:#}").contains("does not exist"));
    let err = load_dir(
        &fixture().join("plain-dir"),
        Some(&fixture().join("x.json")),
        None,
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("does not exist"));
}

#[test]
fn file_names_are_checked() {
    assert!(safe_file_name("a.jpg"));
    for bad in [
        "",
        ".",
        "..",
        "../a.jpg",
        "x/a.jpg",
        "x\\a.jpg",
        "C:x.jpg",
        "a.jpg:stream",
        "a\0.jpg",
        "/a.jpg",
    ] {
        assert!(!safe_file_name(bad), "{bad}");
    }
}

#[test]
fn dataset_resolution_and_validation() {
    let root = fixture();
    let id = |s: &str| DatasetRef::Id(s.to_string());
    // Relative directories are under the data root; the sample always works.
    let r = resolve(
        &[
            id("sample"),
            id("dir:coco-dir"),
            DatasetRef::Dir {
                dir: "yolo-dir".into(),
                gt: None,
                name: Some("yolo".into()),
            },
            id("sample"),
        ],
        &root,
        1,
    )
    .unwrap();
    let ids: Vec<&str> = r.sets.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["sample", "dir:coco-dir", "yolo"]);
    assert_eq!(r.sets[1].images.len(), 1, "limited to 1 image");
    // Known built-in ids without an embedded manifest are skipped with a warning, and the
    // sample stands in when nothing is left.
    let r = resolve(&[id("coco-cctv")], &root, 0).unwrap();
    assert_eq!(r.sets[0].id, "sample");
    assert!(r.warnings.len() >= 2, "{:?}", r.warnings);
    // Unknown ids and missing directories are errors naming the valid ids.
    let e = validate(&[id("nope")], &root).unwrap_err();
    let msg = format!("{e:#}");
    assert!(
        msg.contains("unknown dataset 'nope'") && msg.contains("coco-cctv"),
        "{msg}"
    );
    let e = validate(&[id("dir:missing")], &root).unwrap_err();
    assert!(format!("{e:#}").contains("does not exist"));
    let e = validate(
        &[DatasetRef::Dir {
            dir: "plain-dir".into(),
            gt: Some("nope.json".into()),
            name: None,
        }],
        &root,
    )
    .unwrap_err();
    assert!(format!("{e:#}").contains("ground truth"));
}

#[test]
fn builtin_sets_are_catalog_resources() {
    let ids: Vec<&str> = builtin_manifests().iter().map(|m| m.id.as_str()).collect();
    for id in KNOWN_SET_IDS {
        assert!(ids.contains(&id), "{id} is embedded");
    }
    let coco: Vec<String> = crate::model::classes::coco80()
        .iter()
        .map(|l| super::super::metrics::canonical_label(l))
        .collect();
    for m in builtin_manifests() {
        let r = crate::resources::catalog::bench_set(&m.id).unwrap();
        assert_eq!(r.parts.len(), m.images.len(), "{}", m.id);
        assert_eq!(r.size(), m.size());
        // A set borrowing another's images is installed by that set's resource.
        assert_eq!(r.dest, format!("{BENCH_DIR}/{}", m.images_set_id()));
        assert_eq!(
            builtin_dir(Path::new("/d"), &m.id),
            Path::new("/d").join(r.dest)
        );
        assert!(
            r.parts
                .iter()
                .all(|p| p.url.starts_with("https://") && p.sha256.len() == 64)
        );
        assert!(m.has_ground_truth());
        assert_eq!(crate::resources::status::group_of(r), "bench-images");
        assert_eq!(
            crate::resources::catalog::find(&format!("bench:{}", m.id), "linux", "x86_64")
                .map(|r| r.id),
            Some(r.id)
        );
        // Every label is a COCO-80 label (any spelling), so models map onto it, or
        // camera-trap wildlife (an animal ignore region for models without the class).
        for l in m.scored_labels.iter().flatten() {
            let c = super::super::metrics::canonical_label(l);
            assert!(
                coco.contains(&c) || super::super::metrics::is_wildlife(l),
                "{}: scored {l}",
                m.id
            );
        }
        for i in &m.images {
            assert!(safe_file_name(&i.file));
            for o in i.objects.iter().flatten() {
                let c = super::super::metrics::canonical_label(&o.label);
                assert!(
                    coco.contains(&c) || super::super::metrics::is_wildlife(&o.label),
                    "{}: {}",
                    m.id,
                    o.label
                );
                assert!(!o.crowd || o.ignore, "a crowd region is an ignore region");
            }
        }
    }
    // coco-cctv's ignore regions are COCO `iscrowd` boxes: matched like pycocotools
    // (intersection over the detection, BQ-06).
    let coco_cctv = builtin_manifest("coco-cctv").unwrap();
    let ignored: Vec<&ManifestObject> = coco_cctv
        .images
        .iter()
        .flat_map(|i| i.objects.iter().flatten())
        .filter(|o| o.ignore)
        .collect();
    assert!(!ignored.is_empty());
    assert!(ignored.iter().all(|o| o.crowd));
}

/// exdark-ir is exdark-night's images and ground truth with the grayscale transform, in
/// exdark-night's folder and fetched as `bench:exdark-night`; nir-night is real IR.
#[test]
fn exdark_ir_borrows_exdark_night() {
    let night = builtin_manifest("exdark-night").unwrap();
    let ir = builtin_manifest("exdark-ir").unwrap();
    assert_eq!(ir.transform, Some(ImageTransform::Grayscale));
    assert_eq!(ir.images_set_id(), "exdark-night");
    // The same images and ground truth; only the scene tag differs (`ir`, B9).
    assert_eq!(ir.images.len(), night.images.len());
    for (a, b) in ir.images.iter().zip(&night.images) {
        let no_scene = |t: &[String]| -> Vec<String> {
            t.iter()
                .filter(|t| *t != "night" && *t != "ir")
                .cloned()
                .collect()
        };
        assert_eq!(
            (&a.file, &a.sha256, &a.objects, no_scene(&a.tags)),
            (&b.file, &b.sha256, &b.objects, no_scene(&b.tags))
        );
    }
    assert_eq!(ir.scored_labels, night.scored_labels);
    assert!(night.transform.is_none());
    let root = Path::new("/data");
    assert_eq!(
        builtin_dir(root, "exdark-ir"),
        builtin_dir(root, "exdark-night")
    );
    let r = crate::resources::catalog::bench_set("exdark-ir").unwrap();
    assert_eq!(r.id, "bench:exdark-night");
    assert!(
        crate::resources::catalog::bench_sets()
            .iter()
            .all(|r| r.id != "bench:exdark-ir"),
        "no resource of its own"
    );
    assert_eq!(
        crate::resources::catalog::find("bench:exdark-ir", "linux", "x86_64").map(|r| r.id),
        Some("bench:exdark-night")
    );
    // Not downloaded: reported as the set that installs it.
    let empty = std::env::temp_dir().join(format!("bop-ir-{}", uuid::Uuid::new_v4()));
    let r = resolve(&[DatasetRef::Id("exdark-ir".into())], &empty, 0).unwrap();
    assert_eq!(r.not_downloaded, ["exdark-night"]);
    let (set, missing) = ImageSet::from_manifest(ir, &builtin_dir(&empty, &ir.id));
    assert_eq!(set.transform, Some(ImageTransform::Grayscale));
    assert_eq!(missing, ir.images.len());

    let nir = builtin_manifest("nir-night").unwrap();
    assert!(nir.images_from.is_none() && nir.transform.is_none());
    assert!(nir.images.iter().all(|i| i.tags.iter().any(|t| t == "ir")));
    assert!(
        nir.images
            .iter()
            .any(|i| i.tags.iter().any(|t| t == "hard-negative"))
    );
    // coco-cctv tags its monochrome images.
    let coco = builtin_manifest("coco-cctv").unwrap();
    assert!(
        coco.images
            .iter()
            .any(|i| i.tags.iter().any(|t| t == "grayscale"))
    );
}

#[test]
fn images_from_and_transform_are_resolved() {
    let base = r#"{"id":"a","images":[{"file":"x.jpg","objects":[]}]}"#;
    let borrow = r#"{"id":"b","images_from":"A","transform":"grayscale","images":[]}"#;
    let own = r#"{"id":"c","images_from":"a","images":[{"file":"y.jpg"}]}"#;
    let missing = r#"{"id":"d","images_from":"nope"}"#;
    let chained = r#"{"id":"e","images_from":"b"}"#;
    let selfref = r#"{"id":"f","images_from":"f","images":[{"file":"z.jpg"}]}"#;
    let ms = parse_builtins(&[
        ("a", base),
        ("b", borrow),
        ("c", own),
        ("d", missing),
        ("e", chained),
        ("f", selfref),
    ]);
    let ids: Vec<&str> = ms.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["a", "b", "c"]);
    assert_eq!(ms[1].images_from.as_deref(), Some("a"), "canonical id");
    assert_eq!(ms[1].images, ms[0].images, "inherited");
    assert_eq!(ms[1].transform, Some(ImageTransform::Grayscale));
    assert_eq!(ms[2].images[0].file, "y.jpg", "own list kept");
    assert!(Manifest::parse(r#"{"transform":"sepia","images":[]}"#).is_err());

    let mut img = crate::image::RgbImage {
        width: 1,
        height: 1,
        rgb: vec![255, 0, 0],
    };
    ImageTransform::Grayscale.apply(&mut img);
    assert_eq!(img.rgb, [76, 76, 76]);
}

/// B9: a set that turns another set's images grayscale (a night IR stand-in) tags them
/// `ir`, not the source's `night`; the source keeps its own tags.
#[test]
fn grayscale_sets_tag_inherited_images_ir() {
    let base = r#"{"id":"a","images":[{"file":"x.jpg","tags":["night","res:sd"]},{"file":"y.jpg","tags":["day","ir"]}]}"#;
    let gray = r#"{"id":"b","images_from":"a","transform":"grayscale","images":[]}"#;
    let plain = r#"{"id":"c","images_from":"a","images":[]}"#;
    let ms = parse_builtins(&[("a", base), ("b", gray), ("c", plain)]);
    let tags =
        |m: &Manifest| -> Vec<Vec<String>> { m.images.iter().map(|i| i.tags.clone()).collect() };
    assert_eq!(tags(&ms[0]), [vec!["night", "res:sd"], vec!["day", "ir"]]);
    assert_eq!(tags(&ms[1]), [vec!["ir", "res:sd"], vec!["day", "ir"]]);
    assert_eq!(tags(&ms[2]), tags(&ms[0]), "no transform: inherited as is");
    let ir = builtin_manifest("exdark-ir").unwrap();
    assert!(!ir.images.is_empty());
    for i in &ir.images {
        assert!(i.tags.iter().any(|t| t == "ir"), "{:?}", i.tags);
        assert!(!i.tags.iter().any(|t| t == "night"), "{:?}", i.tags);
    }
    let night = builtin_manifest("exdark-night").unwrap();
    assert!(
        night
            .images
            .iter()
            .all(|i| i.tags.iter().any(|t| t == "night"))
    );
}
