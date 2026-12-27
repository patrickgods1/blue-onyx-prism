//! Tests of the videos an import knows again ([`super`]): the print, the site's id, which earlier import
//! counts, and the sentences. The whole import is tested in `job/tests/repeats.rs`.

use super::*;
use crate::test_dirs::TempDir;

fn go() -> bool {
    false
}

#[test]
fn a_print_is_of_the_size_and_both_ends() {
    let t = TempDir::new("import-print");
    let mib = usize::try_from(END).unwrap();
    let print = |name: &str, bytes: &[u8]| {
        std::fs::write(t.join(name), bytes).unwrap();
        print_of(&t.join(name), &go)
    };
    let big = vec![7u8; 3 * mib];
    let first = print("a.mp4", &big).unwrap();
    assert!(first.starts_with(&format!("{}-", 3 * mib)), "{first}");
    assert_eq!(print("other name.mkv", &big).as_ref(), Some(&first));
    for at in [0, mib - 1, 2 * mib, 3 * mib - 1] {
        let mut b = big.clone();
        b[at] = 8;
        assert_ne!(print("b.mp4", &b).as_ref(), Some(&first), "byte {at}");
    }
    let mut longer = big.clone();
    longer.push(7);
    assert_ne!(print("b.mp4", &longer).as_ref(), Some(&first));
    // Smaller than both ends: every byte counts.
    let small = vec![7u8; mib + 10];
    let whole = print("c.mp4", &small);
    for at in [0, mib - 1, mib, mib + 9] {
        let mut b = small.clone();
        b[at] = 8;
        assert_ne!(print("d.mp4", &b), whole, "byte {at}");
    }
    // Nothing to know again: the extraction says what is wrong.
    assert_eq!(print("empty.mp4", b""), None);
    assert_eq!(print_of(&t.join("missing.mp4"), &go), None);
    assert_eq!(print_of(&t.join("a.mp4"), &|| true), None);
}

#[test]
fn only_a_site_yt_dlp_knows_gives_an_id() {
    let key = |v: serde_json::Value| site_key(&v);
    assert_eq!(
        key(serde_json::json!({"extractor": "Youtube", "id": "dQw4"})).as_deref(),
        Some("youtube:dQw4")
    );
    for v in [
        serde_json::json!({"extractor": "generic", "id": "v"}),
        serde_json::json!({"extractor": "youtube", "id": ""}),
        serde_json::json!({"extractor": "youtube"}),
        serde_json::json!({"id": "v"}),
    ] {
        assert_eq!(key(v), None);
    }
}

fn rel(date: &str, n: &str) -> String {
    format!("day/yard/{date}/20240315T083012500Z_imp-{n}.jpg")
}

fn video(name: &str, print: &str, frames: &[String]) -> ImportedVideo {
    ImportedVideo {
        name: name.into(),
        camera: "yard".into(),
        print: Some(print.into()),
        site: Some(format!("youtube:{print}")),
        seconds: Some(60.0),
        frames: frames.to_vec(),
    }
}

/// `dir` with one import of `videos` listed, the frames of the first there.
fn imported(dir: &Path, created: &str, videos: Vec<ImportedVideo>) {
    for f in videos.first().map(|v| v.frames.as_slice()).unwrap() {
        let jpg = dir.join(f);
        std::fs::create_dir_all(jpg.parent().unwrap()).unwrap();
        std::fs::write(&jpg, b"x").unwrap();
        std::fs::write(jpg.with_extension("json"), b"{}").unwrap();
    }
    let line = ImportLine {
        id: "20261220-120000-ab12".into(),
        created: created.into(),
        source: "s".into(),
        kind: "path".into(),
        license: "l".into(),
        attribution: None,
        frames: 1,
        cameras: vec![],
        scenes: Default::default(),
        videos,
    };
    super::super::write::append_import(dir, &line).unwrap();
}

fn look<'a>(name: &'a str, camera: &'a str, print: &'a str) -> Look<'a> {
    Look {
        path: Path::new("/clips/x.mp4"),
        name,
        camera,
        print: Some(print),
        site: None,
    }
}

#[test]
fn a_video_of_an_earlier_import_counts_while_a_frame_of_it_is_there() {
    let t = TempDir::new("import-known");
    let days = ["2024-03-15", "2024-03-16"];
    let frames = [rel(days[0], "ab12-00003"), rel(days[1], "ab12-00007")];
    imported(
        &t,
        "2026-12-20T23:30:00.000Z",
        vec![
            video("clip.mp4", "9-aa", &frames),
            // Its frames never were there, and a name that is no frame's proves nothing.
            video(
                "gone.mp4",
                "9-bb",
                &[rel(days[0], "ab12-00009"), "x".into()],
            ),
        ],
    );
    let known = || Known::read(&t, Zone::Utc);
    assert_eq!(known().sizes(), HashSet::from([9]));
    assert_eq!(known().problem(), None);
    let mut k = known();
    let same = k.find(&look("clip2.mp4", "yard", "9-aa")).unwrap();
    assert_eq!(
        same.text,
        "clip2.mp4 is the same video as clip.mp4, imported on 2026-12-20"
    );
    assert_eq!((same.seconds, same.of), (Some(60.0), None));
    assert_eq!(
        note(&[same]).unwrap(),
        format!(
            "clip2.mp4 is the same video as clip.mp4, imported on 2026-12-20: skipped, so its \
             frames are not used for both training and testing. To import clip2.mp4 again, first \
             delete the frames it left: the files with _imp-ab12-00003 to _imp-ab12-00007 in their \
             names, in day/yard/2024-03-15, day/yard/2024-03-16 under {}",
            t.display()
        )
    );
    let text = |k: &mut Known, l: Look<'_>| k.find(&l).map(|s| s.text);
    assert_eq!(
        text(&mut k, look("clip.mp4", "porch", "9-aa")).unwrap(),
        "clip.mp4 was imported on 2026-12-20 as camera yard"
    );
    // Another download of the same video, known by the site's id alone.
    let other_bytes = Look {
        site: Some("youtube:9-aa"),
        ..look("clip.mp4", "yard", "8-cc")
    };
    assert!(k.find(&other_bytes).is_some());
    assert!(text(&mut k, look("gone.mp4", "yard", "9-bb")).is_none());
    // One frame left is enough; an image without its sidecar is none.
    std::fs::remove_file(t.join(&frames[0])).unwrap();
    assert!(known().find(&look("c.mp4", "yard", "9-aa")).is_some());
    std::fs::remove_file(t.join(&frames[1]).with_extension("json")).unwrap();
    assert!(known().find(&look("c.mp4", "yard", "9-aa")).is_none());
}

#[test]
fn a_second_copy_in_one_import_is_named() {
    let mut k = Known::default();
    assert!(k.find(&look("a.mp4", "yard", "9-aa")).is_none());
    let no_print = Look {
        print: None,
        ..look("broken.mp4", "yard", "")
    };
    assert!(k.find(&no_print).is_none());
    assert!(k.find(&no_print).is_none(), "nothing to know it by");
    assert!(k.find(&look("b.mp4", "yard", "9-bb")).is_none());
    let mut find = |name: &str, camera: &str, print: &str| {
        let s = k.find(&look(name, camera, print)).unwrap();
        (s.text.clone(), s.of, s)
    };
    let (text, of, one) = find("c.mp4", "porch", "9-bb");
    assert_eq!(
        text,
        "c.mp4 is the same video as b.mp4 (camera yard) in this import"
    );
    assert_eq!(of, Some(3), "its place among the videos that are read");
    let (text, of, two) = find("a.mp4", "yard", "9-aa");
    assert_eq!(
        text,
        "a.mp4 is the same video as another a.mp4 in this import"
    );
    assert_eq!(of, Some(0));
    assert_eq!(note(&[]), None);
    let many = [one.clone(), two.clone(), one.clone(), two, one];
    assert_eq!(
        note(&many).unwrap(),
        "5 videos skipped, so their frames are not used for both training and testing: c.mp4 is the \
         same video as b.mp4 (camera yard) in this import; a.mp4 is the same video as another a.mp4 \
         in this import; c.mp4 is the same video as b.mp4 (camera yard) in this import and 2 more"
    );
}

/// A line from before 0.3.1 has no videos; a damaged one is said, and costs no other line.
#[test]
fn old_and_damaged_lines_are_read_past() {
    let t = TempDir::new("import-known-old");
    assert_eq!(Known::read(&t, Zone::Utc).problem(), None, "no list yet");
    let old = r#"{"id":"a","created":"2026-11-01T00:00:00Z","source":"s","kind":"path","license":"l","frames":1,"cameras":[],"scenes":{}}"#;
    std::fs::write(t.join(IMPORTS_FILE), format!("{old}\n")).unwrap();
    assert_eq!(super::super::write::read_imports(&t).len(), 1);
    let k = Known::read(&t, Zone::Utc);
    assert!(k.sizes().is_empty() && k.problem().is_none());
    std::fs::write(t.join(IMPORTS_FILE), format!("{old}\n{{\"id\":\"to\n")).unwrap();
    imported(
        &t,
        "2026-12-20T00:00:00Z",
        vec![video("a.mp4", "9-aa", &[rel("2024-03-15", "ab12-00001")])],
    );
    let mut k = Known::read(&t, Zone::Utc);
    assert!(k.find(&look("b.mp4", "yard", "9-aa")).is_some());
    let said = k.problem().unwrap();
    assert!(said.contains("could not be read in full"), "{said}");
}
