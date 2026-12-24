//! Tests of the index repair ([`super`]): only lines of frames that lost theirs are added, and
//! nothing else changes.

use super::*;
use crate::collect::labels::strays::Strays;
use std::path::PathBuf;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("bop-reindex-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn day(&self) -> PathBuf {
        self.0.join(DAY)
    }

    /// A whole frame through the one writer: image, sidecar and line.
    fn frame(&self, stem: &str) {
        let mut record = crate::collect::record::tests::record();
        record.scene = "day".into();
        record.camera = "drive".into();
        let day = self.day();
        layout::write_frame(&day, stem, &[0xFF, 0xD8, 1, 2, 3], &mut record).unwrap();
    }

    /// The frame as a copy that missed its line leaves it: the line cut out of the index.
    fn lose_line(&self, stem: &str) {
        let path = self.day().join(INDEX_FILE);
        let kept: Vec<String> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .filter(|l| !l.contains(stem))
            .map(str::to_string)
            .collect();
        std::fs::write(&path, kept.join("\n") + "\n").unwrap();
    }

    fn ids(&self) -> Vec<String> {
        layout::read_index(&self.day().join(INDEX_FILE))
            .into_iter()
            .map(|l| l.id)
            .collect()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const DAY: &str = "day/drive/2026-11-20";
const A: &str = "20261120T000000000Z_aaaaaaaa";
const B: &str = "20261120T000100000Z_bbbbbbbb";
const C: &str = "20261120T000200000Z_cccccccc";

fn tree(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let name = p.strip_prefix(dir).unwrap().to_string_lossy().into_owned();
                out.push((name, std::fs::read(&p).unwrap()));
            }
        }
    }
    out.sort();
    out
}

#[test]
fn frames_that_lost_their_line_get_it_back_and_nothing_else_changes() {
    let d = Dir::new();
    for s in [A, B, C] {
        d.frame(s);
    }
    d.lose_line(B);
    d.lose_line(C);
    let s = strays::find(&d.0);
    assert_eq!(s.unlisted, 2, "{s:?}");
    assert_eq!(s.count, 0, "{s:?}");
    let before = tree(&d.0);
    let line_a = std::fs::read_to_string(d.day().join(INDEX_FILE)).unwrap();

    let r = repair(&d.0, false);
    assert_eq!(
        (r.added, r.days, r.skipped, r.failed_days),
        (2, 1, 0, 0),
        "{r:?}"
    );
    assert_eq!(d.ids(), [A, B, C]);
    // The line already there is byte for byte as it was; every other file is untouched.
    let after = std::fs::read_to_string(d.day().join(INDEX_FILE)).unwrap();
    assert!(after.starts_with(&line_a), "{after}");
    let others = |t: Vec<(String, Vec<u8>)>| {
        t.into_iter()
            .filter(|(n, _)| !n.ends_with(INDEX_FILE))
            .collect::<Vec<_>>()
    };
    assert_eq!(others(tree(&d.0)), others(before));
    assert_eq!(strays::find(&d.0), Strays::default());
    // The line is the one the writer made: the same fields and sizes.
    let want = {
        let c = Dir::new();
        c.frame(B);
        layout::read_index(&c.day().join(INDEX_FILE))
    };
    let got = layout::read_index(&d.day().join(INDEX_FILE));
    assert_eq!(got[1], want[0]);
    // A second run has nothing to do.
    assert_eq!(repair(&d.0, false), Report::default());
}

#[test]
fn a_dry_run_counts_and_writes_nothing() {
    let d = Dir::new();
    d.frame(A);
    d.frame(B);
    d.lose_line(B);
    let before = tree(&d.0);
    let r = repair(&d.0, true);
    assert_eq!((r.added, r.days), (1, 1), "{r:?}");
    assert_eq!(tree(&d.0), before);
}

#[test]
fn a_missing_index_file_is_made() {
    let d = Dir::new();
    d.frame(A);
    std::fs::remove_file(d.day().join(INDEX_FILE)).unwrap();
    assert_eq!(repair(&d.0, false).added, 1);
    assert_eq!(d.ids(), [A]);
}

#[test]
fn a_bad_sidecar_is_skipped_with_its_reason_and_the_rest_are_written() {
    let d = Dir::new();
    for s in [A, B, C] {
        d.frame(s);
        d.lose_line(s);
    }
    std::fs::write(d.day().join(format!("{A}.json")), b"{ not json").unwrap();
    // B's sidecar names another frame.
    let other = std::fs::read_to_string(d.day().join(format!("{C}.json"))).unwrap();
    std::fs::write(d.day().join(format!("{B}.json")), other).unwrap();
    let r = repair(&d.0, false);
    assert_eq!((r.added, r.skipped), (1, 2), "{r:?}");
    assert_eq!(d.ids(), [C]);
    assert!(r.skipped_sample[0].contains("does not parse"), "{r:?}");
    assert!(r.skipped_sample[1].contains("names the frame"), "{r:?}");
}

#[test]
fn the_line_names_the_folder_whatever_the_sidecar_spells() {
    let d = Dir::new();
    d.frame(A);
    let side = d.day().join(format!("{A}.json"));
    let text = std::fs::read_to_string(&side).unwrap();
    let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
    v["camera"] = "Drive Cam".into();
    v["scene"] = "night".into();
    std::fs::write(&side, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
    d.lose_line(A);
    assert_eq!(repair(&d.0, false).added, 1);
    let l = &layout::read_index(&d.day().join(INDEX_FILE))[0];
    assert_eq!((l.scene.as_str(), l.camera.as_str()), ("day", "drive"));
    assert_eq!(strays::find(&d.0), Strays::default());
}

#[test]
fn an_index_that_cannot_be_read_is_left_alone() {
    let d = Dir::new();
    d.frame(A);
    // A folder where the file belongs: reading it fails, and a write would too.
    let path = d.day().join(INDEX_FILE);
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let r = repair(&d.0, false);
    assert_eq!((r.added, r.failed_days), (0, 1), "{r:?}");
    assert!(path.is_dir());
}

#[test]
fn a_frame_a_queue_line_names_is_not_touched() {
    let d = Dir::new();
    d.frame(A);
    d.lose_line(A);
    layout::append_review(&d.0, &[format!("{DAY}/{A}.jpg")]).unwrap();
    // Known to the queue: not unlisted, so no line is written for it.
    assert_eq!(repair(&d.0, false), Report::default());
}

/// A newer version's line this build cannot read in full names its frame all the same: a second
/// line would count the frame twice once that version runs again.
#[test]
fn a_newer_versions_line_gets_no_second_one() {
    let d = Dir::new();
    d.frame(A);
    d.frame(B);
    d.lose_line(B);
    let index = d.day().join(INDEX_FILE);
    let newer = format!("{{\"id\":\"{A}\",\"v\":2}}\n");
    std::fs::write(&index, &newer).unwrap();
    assert_eq!(
        repair(&d.0, true).added,
        1,
        "a dry run says what a run does"
    );
    assert_eq!(repair(&d.0, false).added, 1);
    let text = std::fs::read_to_string(&index).unwrap();
    assert!(text.starts_with(&newer), "{text}");
    assert_eq!(d.ids(), [B]);
}
