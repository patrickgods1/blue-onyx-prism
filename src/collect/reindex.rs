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
//! the index is read again under the lock and a frame it names now is left alone ([`named_frames`]).
//! One day's lines go in one synced write ([`super::layout::append_lines`]). A day whose index cannot
//! be read is left as it is (a rewrite from it would drop its lines); one whose lock is not had in
//! time is counted and left for the next run.
//!
//! The line is [`super::record::IndexLine::of`] the sidecar, with `bytes` the image's and the
//! sidecar's size on disk, and `scene` and `camera` the day folder's, so the line names the frame
//! it sits beside whatever spelling the sidecar has. A sidecar that does not parse, or names
//! another frame than its file does, makes no line: the frame is counted as skipped, with the
//! reason of the first few.
//!
//! A frame can have a line and be unlisted all the same, because this version cannot use the line. One
//! with a damaged byte does not count, so the frame gets a good one beside it. One of whole text may be a
//! newer version's, where a second line would count the frame twice: the frame stays as it is, and the
//! log says so.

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
    /// read, or the write failed. A next run tries them again. A scene or camera folder that could not
    /// be listed counts as one, and so does a review queue that could not be read: what it lists is not
    /// known, so no frame without an index line is touched.
    pub failed_days: u64,
    /// The first [`SAMPLE`] failures, each with the folder or file and the reason.
    pub failed_sample: Vec<String>,
}

/// Write the missing index lines of the dataset folder `dir`; with `dry_run` only count them.
/// Never an error: a folder that cannot be listed or written is in the report.
pub fn repair(dir: &Path, dry_run: bool) -> Report {
    let found = strays::scan(dir);
    let mut report = Report::default();
    for why in &found.unread {
        note_failed(&mut report, format!("{why}; no line is added"));
    }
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
            let known = named_frames(&day, &key, &stems).unwrap_or_default();
            let (lines, skipped) = lines_for(&day, &key, &stems, &known);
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
            Err(reason) => note_failed(&mut report, format!("{key}: {reason}")),
        }
    }
    report
}

fn note_failed(report: &mut Report, why: String) {
    report.failed_days += 1;
    if report.failed_sample.len() < SAMPLE {
        report.failed_sample.push(why);
    }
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
            "  ... and {} more not done",
            r.failed_days - r.failed_sample.len() as u64
        );
    }
    if r.failed_days > 0 {
        let _ = writeln!(out, "Run it again to try what was not done.");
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
    let known = named_frames(day, key, stems).map_err(|e| {
        format!(
            "reading {}: {e}; its index is left as it is",
            path.display()
        )
    })?;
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

/// The frames the index of `day` names in a line of whole text (UTF-8): they get no other line. Warns
/// of those of `stems` whose line this version cannot use, as it cannot help them.
fn named_frames(day: &Path, key: &str, stems: &[String]) -> std::io::Result<HashSet<String>> {
    let bytes = match std::fs::read(day.join(INDEX_FILE)) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(e) => return Err(e),
    };
    let date = key.rsplit('/').next().unwrap_or_default();
    let mut named = HashSet::new();
    // Those a line lists here, as [`strays`] sees it: another program can have added one meanwhile.
    let mut listed = HashSet::new();
    for line in bytes.split(|b| *b == b'\n') {
        let Some((stem, text)) = layout::line_frame(line).zip(std::str::from_utf8(line).ok())
        else {
            continue;
        };
        if serde_json::from_str::<IndexLine>(text)
            .is_ok_and(|l| l.rel(date) == format!("{key}/{stem}.jpg"))
        {
            listed.insert(stem.clone());
        }
        named.insert(stem);
    }
    let unread: Vec<&str> = stems
        .iter()
        .filter(|s| named.contains(*s) && !listed.contains(*s))
        .map(String::as_str)
        .collect();
    if !unread.is_empty() {
        tracing::warn!(
            "{}: {} frame(s) stay unlisted: their index line cannot be read by this version, or names \
             another camera (a newer version's, or a damaged one): {}{}",
            day.display(),
            unread.len(),
            unread
                .iter()
                .take(SAMPLE)
                .copied()
                .collect::<Vec<_>>()
                .join(", "),
            if unread.len() > SAMPLE { ", ..." } else { "" }
        );
    }
    Ok(named)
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
mod tests;
