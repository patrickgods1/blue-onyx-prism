//! Index repair: write the `index.jsonl` lines a copy or restore of a dataset folder left behind,
//! from the sidecars of the frames they belong to (`blue-onyx-prism repair-index`, and the Review
//! tab's Rescan with `repair_index`).
//!
//! The frames are those [`super::labels::strays::scan`] calls *unlisted*: a `<stem>.jpg` in a
//! day folder with a `<stem>.json` beside it, that no index line (of its day or of another that
//! names it) and no review-queue line names. The collector and the import write the image, the
//! sidecar and the line together ([`super::layout::write_frame`]), so such a frame is whole but for
//! its line, as when a folder was copied while the collector wrote to it, or an `index.jsonl` was
//! restored from an older copy than its images.
//!
//! Only lines are added; no image, sidecar or label file is touched, and a line already there is
//! never changed or removed. Each day folder is done on its own, under the dataset's index lock
//! ([`super::layout::lock_index`], shared with the collector's append, an import and retention's
//! rewrite, in any process), so a frame the collector writes meanwhile is not lost or listed twice:
//! the index is read again under the lock and a frame it names now is left alone. One day's lines go in
//! one synced write ([`super::layout::append_lines`]). A day whose index cannot be read is left as
//! it is (a rewrite from it would drop its lines); one whose lock is not had in time is counted
//! and left for the next run.
//!
//! The line is [`super::record::IndexLine::of`] the sidecar, with `bytes` the image's and the
//! sidecar's size on disk, and `scene` and `camera` the day folder's, so the line names the frame
//! it sits beside whatever spelling the sidecar has. A sidecar that does not parse, or names
//! another frame than its file does, makes no line: the frame is counted as skipped, with the
//! reason of the first few.

use super::labels::strays;
use super::layout::{self, INDEX_FILE};
use super::record::{IndexLine, Record};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Skipped frames an answer names.
pub const SAMPLE: usize = 5;

/// What a repair did (or, with `dry_run`, would do).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Lines written (with `dry_run`: frames that would get one).
    pub added: u64,
    /// Day folders that got lines.
    pub days: u64,
    /// Frames left without a line: an unreadable or mismatched sidecar.
    pub skipped: u64,
    /// The first [`SAMPLE`] skipped frames, each with the reason.
    pub skipped_sample: Vec<String>,
    /// Day folders left as they are: their lock was not had in time, their index could not be
    /// read, or the write failed. A next run tries them again.
    pub failed_days: u64,
    /// The first [`SAMPLE`] failures, each with the day and the reason.
    pub failed_sample: Vec<String>,
}

/// Write the missing index lines of the dataset folder `dir`; with `dry_run` only count them.
/// Never an error: a folder that cannot be listed or written is in the report.
pub fn repair(dir: &Path, dry_run: bool) -> Report {
    let found = strays::scan(dir);
    let mut report = Report::default();
    // By day folder (`scene/camera/date`), the stems in sorted order (their time order).
    let mut by_day: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for rel in &found.unlisted {
        if let Some(r) = layout::parse_rel(rel) {
            by_day.entry(r.day_dir()).or_default().push(r.stem);
        }
    }
    for (key, stems) in by_day {
        let day = dir.join(&key);
        if dry_run {
            let (lines, skipped) = lines_for(&day, &key, &stems, &HashSet::new());
            report.added += lines.len() as u64;
            note_skipped(&mut report, skipped);
            report.days += u64::from(!lines.is_empty());
            continue;
        }
        match repair_day(&day, &key, &stems) {
            Ok((added, skipped)) => {
                report.added += added;
                report.days += u64::from(added > 0);
                note_skipped(&mut report, skipped);
            }
            Err(reason) => {
                report.failed_days += 1;
                if report.failed_sample.len() < SAMPLE {
                    report.failed_sample.push(format!("{key}: {reason}"));
                }
            }
        }
    }
    report
}

/// The report as the command prints it (`dry_run`: what a run would do).
pub fn report_text(dir: &Path, r: &Report, dry_run: bool) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}: {} index line(s) {} in {} day folder(s).",
        dir.display(),
        r.added,
        if dry_run {
            "would be written"
        } else {
            "written"
        },
        r.days
    );
    for s in &r.skipped_sample {
        let _ = writeln!(out, "  left out: {s}");
    }
    if r.skipped > r.skipped_sample.len() as u64 {
        let _ = writeln!(
            out,
            "  ... and {} more left out",
            r.skipped - r.skipped_sample.len() as u64
        );
    }
    for s in &r.failed_sample {
        let _ = writeln!(out, "  not done: {s}");
    }
    if r.failed_days > r.failed_sample.len() as u64 {
        let _ = writeln!(
            out,
            "  ... and {} more day folder(s) not done",
            r.failed_days - r.failed_sample.len() as u64
        );
    }
    if r.failed_days > 0 {
        let _ = writeln!(out, "Run it again to retry the day folders not done.");
    } else if r.added > 0 && !dry_run {
        let _ = writeln!(
            out,
            "A running service shows the frames after Rescan folder on the Review tab."
        );
    }
    out
}

fn note_skipped(report: &mut Report, skipped: Vec<String>) {
    report.skipped += skipped.len() as u64;
    for s in skipped {
        if report.skipped_sample.len() < SAMPLE {
            report.skipped_sample.push(s);
        }
    }
}

/// One day folder under the index lock: its lines added, and the frames skipped.
fn repair_day(day: &Path, key: &str, stems: &[String]) -> Result<(u64, Vec<String>), String> {
    let lock = layout::lock_index(day).map_err(|e| format!("{e:#}"))?;
    let path = day.join(INDEX_FILE);
    let index = layout::read_lines::<IndexLine>(&path);
    if let Some(e) = index.failed {
        return Err(format!("reading {e}; its index is left as it is"));
    }
    let known: HashSet<String> = index.lines.into_iter().map(|l| l.id).collect();
    let (lines, skipped) = lines_for(day, key, stems, &known);
    if lines.is_empty() {
        return Ok((0, skipped));
    }
    let texts: Vec<String> = lines
        .iter()
        .filter_map(|l| serde_json::to_string(l).ok())
        .collect();
    layout::append_lines(&path, &texts, true)
        .map_err(|e| format!("writing {}: {e}", path.display()))?;
    drop(lock);
    super::labels::index::day_written(day);
    Ok((texts.len() as u64, skipped))
}

/// The lines for `stems` of `day` (`key` = `scene/camera/date`) that `known` does not name, and the
/// frames with no usable sidecar, each as `<key>/<stem>.jpg: <why>`.
fn lines_for(
    day: &Path,
    key: &str,
    stems: &[String],
    known: &HashSet<String>,
) -> (Vec<IndexLine>, Vec<String>) {
    let (scene, camera) = {
        let mut parts = key.split('/');
        (
            parts.next().unwrap_or_default(),
            parts.next().unwrap_or_default(),
        )
    };
    let mut lines = Vec::new();
    let mut skipped = Vec::new();
    for stem in stems.iter().filter(|s| !known.contains(*s)) {
        match line_of(day, stem, scene, camera) {
            Ok(line) => lines.push(line),
            Err(why) => skipped.push(format!("{key}/{stem}.jpg: {why}")),
        }
    }
    (lines, skipped)
}

/// The line of the frame `stem` of `day`, from its sidecar.
fn line_of(day: &Path, stem: &str, scene: &str, camera: &str) -> Result<IndexLine, String> {
    let image = std::fs::metadata(day.join(format!("{stem}.jpg")))
        .map_err(|e| format!("the image cannot be read ({e})"))?;
    let (record, bytes) = sidecar_of(day, stem)?;
    let mut line = IndexLine::of(&record, image.len() + bytes);
    line.scene = scene.to_string();
    line.camera = camera.to_string();
    Ok(line)
}

/// The sidecar of the frame `stem` of `day` and its size: `<stem>.json` is one when it parses as a
/// [`Record`] of that frame (LabelMe writes a file of that name beside any image). Err: why not.
pub(crate) fn sidecar_of(day: &Path, stem: &str) -> Result<(Record, u64), String> {
    let bytes = std::fs::read(day.join(format!("{stem}.json")))
        .map_err(|e| format!("the sidecar cannot be read ({e})"))?;
    let record: Record =
        serde_json::from_slice(&bytes).map_err(|e| format!("the sidecar does not parse ({e})"))?;
    if record.id != stem {
        return Err(format!("its sidecar names the frame {}", record.id));
    }
    Ok((record, bytes.len() as u64))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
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
}
