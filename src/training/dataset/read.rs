//! Step 1, read: a review export or another YOLO folder ([`read_export`]) and a public set
//! ([`read_public_set`]) as a [`Source`].
//!
//! A file or folder that is not there and one that cannot be read are two answers ([`if_there`]):
//! the first may have a meaning (no list of held-out images, no ignore regions), the second stops
//! the read and names it, or the run would train on what the folder says not to. Only the notes
//! that rank frames ([`read_frame_notes`], [`read_rejected`]) are a warning then.

use super::{Frame, Public, SCENES, Source, SplitHint, UNKNOWN, YoloBox, file_name, stem};
use crate::benchmark::images::{self, Manifest};
use crate::collect::labels::SizeFloor;
use crate::collect::labels::bulk;
use crate::collect::labels::export::{
    FRAMES_FILE, FRAMES_VERSION, FrameNotes, HARD_NEGATIVES_FILE, IGNORE_FILE, IGNORE_VERSION,
    IgnoreBox, IgnoreFile,
};
use crate::collect::layout;
use crate::json_aside::read_retrying;
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

const SPLIT_DIRS: [(&str, SplitHint); 5] = [
    ("train", SplitHint::Train),
    ("val", SplitHint::Heldout),
    ("valid", SplitHint::Heldout),
    ("test", SplitHint::Heldout),
    ("heldout", SplitHint::Heldout),
];
/// Most frames read from one source.
pub const MAX_FRAMES: usize = 500_000;

/// The error text of a file or folder that is there and did not read.
fn cannot_read(path: &Path) -> String {
    format!(
        "{} cannot be read; check that its drive is connected, that it is not a link whose target is \
         gone, and that this account may read it, then try again",
        path.display()
    )
}

/// `r`, what the source folder `dir` answered for `path` in it; None = nothing is there. "Not
/// found" says so only when it is certain ([`layout::file_gone`]: Windows answers it for every file
/// of a share or drive that is itself gone); a file in the place of a folder on the way holds
/// nothing. Any other error names `path`. A link without a target on the way answers like nothing:
/// whoever looks into a folder of `dir` looks at the folder itself first.
fn if_there<T>(r: std::io::Result<T>, path: &Path, dir: &Path) -> Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.kind() == ErrorKind::NotFound && layout::file_gone(path, dir) => Ok(None),
        Err(e) if e.kind() == ErrorKind::NotADirectory && path.symlink_metadata().is_err() => {
            Ok(None)
        }
        Err(e) => Err(e).with_context(|| cannot_read(path)),
    }
}

/// The bytes of `path` in the source folder `dir`; None = no such file ([`if_there`]). One that
/// fails is tried again ([`read_retrying`]): another program may hold it for a moment.
fn read_if_there(path: &Path, dir: &Path) -> Result<Option<Vec<u8>>> {
    let r = match std::fs::read(path) {
        Err(e) if !matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            read_retrying(path).and_then(|b| b.ok_or_else(|| ErrorKind::NotFound.into()))
        }
        r => r,
    };
    if_there(r, path, dir)
}

/// [`read_if_there`] as text, without a byte-order mark at its start (some Windows editors write
/// one). Anything but UTF-8 is an error: Windows PowerShell's `>` writes UTF-16, and a list of
/// held-out images nobody can read is not an empty one. A zero character is UTF-16 without a mark.
fn text_if_there(path: &Path, dir: &Path) -> Result<Option<String>> {
    let Some(bytes) = read_if_there(path, dir)? else {
        return Ok(None);
    };
    let text = String::from_utf8(bytes)
        .ok()
        .filter(|t| !t.contains('\0'))
        .with_context(|| {
            format!(
                "{} is not plain text in UTF-8, so it cannot be used; save it as UTF-8, or replace \
                 it",
                path.display()
            )
        })?;
    Ok(Some(match text.strip_prefix('\u{feff}') {
        Some(t) => t.to_string(),
        None => text,
    }))
}

/// What is at `path` in the source folder `dir`, links followed; None = nothing ([`if_there`]).
fn stat_if_there(path: &Path, dir: &Path) -> Result<Option<std::fs::Metadata>> {
    if_there(std::fs::metadata(path), path, dir)
}

/// Whether the folder `path` is in the source folder `dir`.
fn folder_there(path: &Path, dir: &Path) -> Result<bool> {
    Ok(stat_if_there(path, dir)?.is_some_and(|m| m.is_dir()))
}

/// The image files in `folder` of the source folder `dir`, sorted. An image by extension; hidden
/// files (macOS AppleDouble `._x.jpg`) are not. The benchmark loader's rule
/// ([`images::is_image`]), so an export the benchmark then reads sees the same files. An entry that
/// cannot be read is an error: it could be an image, held out too.
fn images_in(folder: &Path, dir: &Path) -> Result<Vec<PathBuf>> {
    let reading = || cannot_read(folder);
    let mut v: Vec<PathBuf> = Vec::new();
    for entry in std::fs::read_dir(folder).with_context(reading)? {
        #[cfg(test)]
        let entry = layout::broken_at(folder, v.len()).map_or(entry, Err);
        let path = entry.with_context(reading)?.path();
        if images::is_image(&path) && stat_if_there(&path, dir)?.is_some_and(|m| m.is_file()) {
            v.push(path);
        }
    }
    v.sort();
    Ok(v)
}

/// Class names of a YOLO folder: `classes.txt`, else `data.yaml` / `dataset.yaml`.
pub fn read_classes(dir: &Path) -> Result<Vec<String>> {
    let txt = dir.join("classes.txt");
    if let Some(text) = text_if_there(&txt, dir)? {
        let names: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
        if names.is_empty() {
            bail!("{} lists no class", txt.display());
        }
        return Ok(names);
    }
    for y in ["data.yaml", "dataset.yaml"] {
        let p = dir.join(y);
        if let Some(text) = text_if_there(&p, dir)? {
            return images::parse_yolo_yaml(&text)
                .with_context(|| format!("parsing {}", p.display()));
        }
    }
    bail!(
        "{} has no classes.txt or data.yaml: it is not a YOLO export (export from the Dataset tab \
         with the YOLO format)",
        dir.display()
    )
}

/// Parse one YOLO label file (`class cx cy w h` or a polygon `class x1 y1 x2 y2 ...`,
/// normalized). Errors name the line and the value's place, never its text. Zero-size boxes are left out.
pub fn parse_labels(text: &str, classes: &[String]) -> Result<Vec<YoloBox>> {
    const TOL: f32 = 1e-3;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        let f: Vec<&str> = line.split_whitespace().collect();
        let Some((c, rest)) = f.split_first() else {
            continue;
        };
        let id: usize = c
            .parse()
            .map_err(|_| anyhow!("line {n}: the class is not a number"))?;
        let Some(class) = classes.get(id) else {
            bail!(
                "line {n}: class {id} is not in the class list ({} classes)",
                classes.len()
            );
        };
        let v = rest
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let x: f32 = s
                    .parse()
                    .map_err(|_| anyhow!("line {n}: value {} is not a number", i + 1))?;
                if !x.is_finite() || !(-TOL..=1.0 + TOL).contains(&x) {
                    bail!(
                        "line {n}: value {} is not a normalized coordinate (0..1)",
                        i + 1
                    );
                }
                Ok(x.clamp(0.0, 1.0))
            })
            .collect::<Result<Vec<f32>>>()?;
        let (cx, cy, w, h) = match v.as_slice() {
            [cx, cy, w, h] => (*cx, *cy, *w, *h),
            pts if pts.len() >= 6 && pts.len() % 2 == 0 => {
                let xs = pts.iter().step_by(2);
                let ys = pts.iter().skip(1).step_by(2);
                let (x0, x1) = xs.fold((1f32, 0f32), |(a, b), &x| (a.min(x), b.max(x)));
                let (y0, y1) = ys.fold((1f32, 0f32), |(a, b), &y| (a.min(y), b.max(y)));
                ((x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0)
            }
            _ => bail!(
                "line {n}: expected `class cx cy w h` or a polygon, found {} values",
                v.len()
            ),
        };
        if w > 0.0 && h > 0.0 {
            out.push(YoloBox {
                class: class.clone(),
                cx,
                cy,
                w,
                h,
            });
        }
    }
    Ok(out)
}

/// Scene, camera, day and hard-negative of an image from benchmark-manifest tags.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Meta {
    pub(super) scene: Option<String>,
    pub(super) camera: Option<String>,
    pub(super) day: Option<String>,
    hard_negative: bool,
    size: Option<(u32, u32)>,
}

fn meta_from_tags(tags: &[String]) -> Meta {
    let mut m = Meta::default();
    for t in tags {
        let t = t.trim();
        if let Some(c) = t.strip_prefix("camera:") {
            m.camera = Some(c.to_string());
        } else if let Some(d) = t.strip_prefix("date:") {
            m.day = Some(d.to_string());
        } else if SCENES.contains(&t) {
            // `night` + `ir` tags together: IR.
            if m.scene.as_deref() != Some("ir") {
                m.scene = Some(t.to_string());
            }
        } else if t == "hard-negative" {
            m.hard_negative = true;
        }
    }
    if m.scene.is_none() && tags.iter().any(|t| t == "grayscale") {
        m.scene = Some("ir".into());
    }
    m
}

/// Scene, camera and day from a review export's flat name (`<scene>.<camera>.<date>.<stem>`) or
/// a collector stem (the date only): the stem's first 8 digits are the date of its day folder,
/// UTC in an old stem (`20261022T123456789Z_<id>`) and the configured zone's in a new one
/// (`20261022T053456789-0700_<id>`, `...p0530_<id>`), so the camera day matches the folder.
pub(super) fn meta_from_name(stem: &str) -> Meta {
    let parts: Vec<&str> = stem.split('.').collect();
    if let [scene, camera, date, _] = parts.as_slice()
        && SCENES.contains(scene)
    {
        return Meta {
            scene: Some((*scene).to_string()),
            camera: Some((*camera).to_string()),
            day: Some((*date).to_string()),
            ..Meta::default()
        };
    }
    let b = stem.as_bytes();
    if b.len() >= 9 && b.get(8) == Some(&b'T') && b.iter().take(8).all(u8::is_ascii_digit) {
        let d = |r: std::ops::Range<usize>| stem.get(r).unwrap_or_default();
        return Meta {
            day: Some(format!("{}-{}-{}", d(0..4), d(4..6), d(6..8))),
            ..Meta::default()
        };
    }
    Meta::default()
}

/// Tags of every image in a `manifest.json` of the folder (or its `benchmark/`), by file name. One
/// that is no manifest, or no text, is only a warning: it may belong to another tool.
fn manifest_meta(dir: &Path, warnings: &mut Vec<String>) -> Result<BTreeMap<String, Meta>> {
    let mut out = BTreeMap::new();
    let benchmark = dir.join("benchmark");
    stat_if_there(&benchmark, dir)?;
    for p in [dir.join("manifest.json"), benchmark.join("manifest.json")] {
        let Some(bytes) = read_if_there(&p, dir)? else {
            continue;
        };
        let parsed = String::from_utf8(bytes)
            .ok()
            .and_then(|text| Manifest::parse(&text).ok());
        let Some(m) = parsed else {
            warnings.push(format!(
                "{} is not a benchmark manifest this build understands, so its scenes, cameras and \
                 days are not used. Where the file names do not say them either, frames of one day \
                 can end up in both training and testing, and the scores then read too high. Repair \
                 it; if it belongs to another program, leave it or move it to another folder",
                p.display()
            ));
            continue;
        };
        for i in m.images {
            let mut meta = meta_from_tags(&i.tags);
            meta.size = i.width.zip(i.height);
            out.entry(i.file).or_insert(meta);
        }
    }
    Ok(out)
}

/// The file that lists the held-out images of a flat folder, the first of these that is there, and
/// the image file names in it. Not the label file of one of its `images` (`test.txt` beside
/// `test.jpg`, with none in `labels/`): that one is read as such.
fn heldout_list(dir: &Path, images: &[PathBuf]) -> Result<Option<(PathBuf, BTreeSet<String>)>> {
    for n in ["heldout.txt", "test.txt"] {
        let p = dir.join(n);
        if images.iter().any(|i| i.with_extension("txt") == p)
            && stat_if_there(&dir.join("labels").join(n), dir)?.is_none()
        {
            continue;
        }
        let text = text_if_there(&p, dir).context("the list of held-out images cannot be used")?;
        if let Some(text) = text {
            let names = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| file_name(Path::new(l)))
                .collect();
            return Ok(Some((p, names)));
        }
    }
    Ok(None)
}

/// What a folder's [`IGNORE_FILE`] says, by image file name.
#[derive(Debug, Default)]
struct IgnoreRead {
    /// The regions, and which of them the export's size floor made ([`Frame::floor_regions`]).
    regions: BTreeMap<String, (Vec<YoloBox>, Vec<usize>)>,
    parked: BTreeMap<String, Vec<String>>,
    /// [`IgnoreFile::size_floor`].
    size_floor: Option<SizeFloor>,
}

/// The [`IgnoreRead`] of a folder; no file = nothing (exports of older versions). A file that
/// cannot be read is an error: going on without it would teach the objects it lists as background.
fn read_ignore(dir: &Path) -> Result<IgnoreRead> {
    let p = dir.join(IGNORE_FILE);
    let Some(bytes) = read_if_there(&p, dir)? else {
        return Ok(IgnoreRead::default());
    };
    let file: IgnoreFile = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "{} is damaged, so this run cannot tell which objects not to train on; export the \
             frames again from the Dataset tab",
            p.display()
        )
    })?;
    if file.version > IGNORE_VERSION {
        bail!(
            "{} has version {}, newer than this build understands ({IGNORE_VERSION}); update Blue \
             Onyx Prism or export the frames again",
            p.display(),
            file.version
        );
    }
    // Normalized coordinates, 6 decimals: an f32 holds them.
    #[allow(clippy::cast_possible_truncation)]
    let unit = |v: f64| (v as f32).clamp(0.0, 1.0);
    let to_box = |b: &IgnoreBox| YoloBox {
        class: b.label.clone(),
        cx: unit(b.cx),
        cy: unit(b.cy),
        w: unit(b.w),
        h: unit(b.h),
    };
    Ok(IgnoreRead {
        regions: file
            .images
            .iter()
            .map(|(name, list)| {
                let floor: Vec<usize> = list
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| b.size_floor)
                    .map(|(i, _)| i)
                    .collect();
                (name.clone(), (list.iter().map(to_box).collect(), floor))
            })
            .collect(),
        parked: file.parked,
        size_floor: file.size_floor,
    })
}

/// The [`FrameNotes`] of a folder; None = no file, or one this build cannot read (a warning: the
/// notes rank frames and inform the report, a frame is the same without them).
fn read_frame_notes(dir: &Path, warnings: &mut Vec<String>) -> Option<FrameNotes> {
    let p = dir.join(FRAMES_FILE);
    let bytes = match read_if_there(&p, dir) {
        Ok(b) => b?,
        Err(e) => {
            warnings.push(format!(
                "{e:#}. This run does not know which frames were confirmed empty, accepted in bulk \
                 or picked at random"
            ));
            return None;
        }
    };
    match serde_json::from_slice::<FrameNotes>(&bytes) {
        Ok(n) if n.version <= FRAMES_VERSION => Some(n),
        Ok(n) => {
            warnings.push(format!(
                "{} has version {}, newer than this build understands: frames confirmed empty are \
                 not preferred; update Blue Onyx Prism or export the frames again",
                p.display(),
                n.version
            ));
            None
        }
        Err(e) => {
            warnings.push(format!(
                "{} is damaged ({e}): frames confirmed empty are not preferred; export the frames \
                 again from the Dataset tab",
                p.display()
            ));
            None
        }
    }
}

/// The image file names of a folder's `hard_negatives.json` with a box a reviewer rejected. No
/// file = none. A dismissal ([`bulk::is_dismissal`]) is a labelers run's own filter, and a reject
/// for the class list ([`bulk::OTHER_CLASS_REASON`]) says the class is unwanted, not that the box
/// was wrong; exports of older versions may list both.
fn read_rejected(dir: &Path, warnings: &mut Vec<String>) -> BTreeSet<String> {
    #[derive(Deserialize)]
    struct Rejected {
        file: String,
        #[serde(default)]
        reason: Option<String>,
    }
    let p = dir.join(HARD_NEGATIVES_FILE);
    let bytes = match read_if_there(&p, dir) {
        Ok(Some(b)) => b,
        Ok(None) => return BTreeSet::new(),
        Err(e) => {
            warnings.push(format!(
                "{e:#}. Frames with rejected boxes are not preferred as negatives in this run"
            ));
            return BTreeSet::new();
        }
    };
    match serde_json::from_slice::<Vec<Rejected>>(&bytes) {
        Ok(v) => v
            .into_iter()
            .filter(|b| {
                let reason = b.reason.as_deref();
                !bulk::is_dismissal(reason) && reason != Some(bulk::OTHER_CLASS_REASON)
            })
            .map(|b| b.file)
            .collect(),
        Err(e) => {
            warnings.push(format!(
                "{} is damaged ({e}): frames with rejected boxes are not preferred as negatives; \
                 export the frames again from the Dataset tab",
                p.display()
            ));
            BTreeSet::new()
        }
    }
}

/// Whether `dir` is a review export that holds a label file per image (an empty one for a frame
/// without objects): its `export.json` lists the YOLO format, or is damaged and says nothing against
/// it. Other YOLO folders have no such file and may leave out the label files of background images.
fn wrote_every_label(dir: &Path) -> Result<bool> {
    let Some(bytes) = read_if_there(&dir.join("export.json"), dir)? else {
        return Ok(false);
    };
    Ok(serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| v.get("formats")?.as_array().cloned())
        .is_none_or(|formats| formats.iter().any(|f| f == "yolo")))
}

/// Read a review export / YOLO folder (see the docs of [`super`]).
pub fn read_export(dir: &Path) -> Result<Source> {
    match std::fs::metadata(dir) {
        Ok(m) if m.is_dir() => {}
        Err(e) if e.kind() != ErrorKind::NotFound => {
            return Err(e).with_context(|| format!("dataset folder {}", cannot_read(dir)));
        }
        _ => bail!("dataset folder {} does not exist", dir.display()),
    }
    let classes = read_classes(dir)?;
    let mut warnings = Vec::new();
    let meta = manifest_meta(dir, &mut warnings)?;
    let mut ignore = read_ignore(dir)?;
    let notes = read_frame_notes(dir, &mut warnings);
    let notes_known = notes.is_some();
    let names_of = |pick: fn(&FrameNotes) -> &Vec<String>| -> BTreeSet<&str> {
        notes
            .iter()
            .flat_map(|n| pick(n).iter().map(String::as_str))
            .collect()
    };
    let empty_confirmed = names_of(|n| &n.empty_confirmed);
    let bulk_accepted = names_of(|n| &n.bulk_accepted);
    let random_pick = names_of(|n| &n.random_pick);
    let rejected = read_rejected(dir, &mut warnings);
    // (image, label file, hint)
    let mut entries: Vec<(PathBuf, PathBuf, SplitHint)> = Vec::new();
    let images_dir = dir.join("images");
    let mut splits = Vec::new();
    for (d, hint) in SPLIT_DIRS {
        if folder_there(&images_dir.join(d), dir)? {
            splits.push((d, hint));
        }
    }
    let labels_dir = dir.join("labels");
    // A link without a target would make every label file "not there" ([`if_there`]).
    stat_if_there(&labels_dir, dir)?;
    let flat = splits.is_empty();
    if !flat {
        for (d, hint) in splits {
            let labels = labels_dir.join(d);
            stat_if_there(&labels, dir)?;
            for img in images_in(&images_dir.join(d), dir)? {
                let label = labels.join(format!("{}.txt", stem(&img)));
                entries.push((img, label, hint));
            }
        }
    } else {
        let img_dir = if folder_there(&images_dir, dir)? {
            images_dir
        } else {
            dir.to_path_buf()
        };
        let images = images_in(&img_dir, dir)?;
        let heldout = heldout_list(dir, &images)?;
        let mut found = BTreeSet::new();
        for img in images {
            let label = labels_dir.join(format!("{}.txt", stem(&img)));
            let name = file_name(&img);
            let hint = match &heldout {
                Some((_, h)) if h.contains(&name) => {
                    found.insert(name);
                    SplitHint::Heldout
                }
                Some(_) => SplitHint::Train,
                None => SplitHint::None,
            };
            entries.push((img, label, hint));
        }
        if let Some((list, names)) = &heldout
            && names.len() > found.len()
        {
            warnings.push(format!(
                "{} of the {} image(s) that {} lists are not in {}, so they hold nothing out. Write \
                 one image file name per line, with its ending (.jpg)",
                names.len() - found.len(),
                names.len(),
                list.display(),
                img_dir.display()
            ));
        }
    }
    if entries.is_empty() {
        bail!(
            "no .jpg/.png images in {} (images/, images/train/ or the folder itself)",
            dir.display()
        );
    }
    if entries.len() > MAX_FRAMES {
        bail!(
            "{} has {} images; at most {MAX_FRAMES} are read from one folder",
            dir.display(),
            entries.len()
        );
    }
    let every_label_written = wrote_every_label(dir)?;
    let mut missing = 0usize;
    let mut frames = Vec::with_capacity(entries.len());
    let size_floor = ignore.size_floor;
    for (img, mut label, split) in entries {
        // Unknown is not empty: its objects would train as background.
        let unknown = || {
            format!(
                "the objects of {} are unknown without its label file",
                file_name(&img)
            )
        };
        let mut text = text_if_there(&label, dir).with_context(unknown)?;
        if text.is_none() && flat {
            let beside = img.with_extension("txt");
            text = text_if_there(&beside, dir).with_context(unknown)?;
            if text.is_some() {
                label = beside;
            }
        }
        let boxes = match text {
            Some(t) => {
                parse_labels(&t, &classes).with_context(|| format!("in {}", label.display()))?
            }
            None if !every_label_written => {
                missing += 1;
                Vec::new()
            }
            None => bail!(
                "{} is missing, but this export wrote a label file for every image, so the \
                 objects of {} are lost and it would train as empty; export the frames again \
                 from the Dataset tab",
                label.display(),
                file_name(&img)
            ),
        };
        let name = file_name(&img);
        let m = meta.get(&name).cloned().unwrap_or_default();
        let n = meta_from_name(&stem(&img));
        let (regions, floor_regions) = ignore.regions.remove(&name).unwrap_or_default();
        frames.push(Frame {
            boxes,
            ignore: regions,
            floor_regions,
            parked: ignore.parked.remove(&name).unwrap_or_default(),
            scene: m.scene.or(n.scene),
            camera: m.camera.or(n.camera).unwrap_or_else(|| UNKNOWN.into()),
            day: m.day.or(n.day).unwrap_or_else(|| UNKNOWN.into()),
            split,
            hard_negative: m.hard_negative || empty_confirmed.contains(name.as_str()),
            human_rejected: rejected.contains(&name),
            bulk_accepted: bulk_accepted.contains(name.as_str()),
            random_pick: random_pick.contains(name.as_str()),
            size: m.size,
            image: img,
        });
    }
    if missing > 0 {
        warnings.push(format!(
            "{missing} image(s) in {} have no label file and count as frames without objects",
            dir.display()
        ));
    }
    Ok(Source {
        dir: dir.to_path_buf(),
        public: None,
        classes,
        frames,
        warnings,
        notes_known,
        size_floor,
    })
}

/// Read a public subset installed in `dir` from its benchmark-format `manifest` (pixel boxes,
/// tags). Images that are missing, unannotated or carry `ignore` regions (an unlabelled object
/// would be trained as background) are left out. While `dir` is there, an image is missing only when
/// that is certain ([`if_there`]); without it nothing was downloaded yet.
pub fn read_public_set(dir: &Path, manifest: &Manifest) -> Result<Source> {
    let mut classes: Vec<String> = Vec::new();
    let mut frames = Vec::new();
    let mut skipped = 0usize;
    let installed = dir.is_dir();
    for i in &manifest.images {
        let img = dir.join(&i.file);
        let downloaded = installed && stat_if_there(&img, dir)?.is_some_and(|m| m.is_file());
        let Some(objects) = i.objects.as_ref().filter(|_| downloaded) else {
            skipped += 1;
            continue;
        };
        if objects.iter().any(|o| o.ignore || o.crowd) {
            skipped += 1;
            continue;
        }
        let size = match i.width.zip(i.height) {
            Some(s) => s,
            None => match image::image_dimensions(&img) {
                Ok(s) => s,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            },
        };
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        let mut boxes = Vec::new();
        for o in objects {
            if !classes.contains(&o.label) {
                classes.push(o.label.clone());
            }
            let [x0, y0, x1, y1] = o.bbox;
            let (x0, x1) = ((x0 / w).clamp(0.0, 1.0), (x1 / w).clamp(0.0, 1.0));
            let (y0, y1) = ((y0 / h).clamp(0.0, 1.0), (y1 / h).clamp(0.0, 1.0));
            if x1 > x0 && y1 > y0 {
                boxes.push(YoloBox {
                    class: o.label.clone(),
                    cx: (x0 + x1) / 2.0,
                    cy: (y0 + y1) / 2.0,
                    w: x1 - x0,
                    h: y1 - y0,
                });
            }
        }
        let m = meta_from_tags(&i.tags);
        frames.push(Frame {
            image: img,
            boxes,
            ignore: Vec::new(),
            floor_regions: Vec::new(),
            parked: Vec::new(),
            scene: m.scene,
            camera: m.camera.unwrap_or_else(|| manifest.id.clone()),
            day: m.day.unwrap_or_else(|| UNKNOWN.into()),
            split: SplitHint::Train,
            hard_negative: m.hard_negative || i.tags.iter().any(|t| t == "empty"),
            human_rejected: false,
            bulk_accepted: false,
            random_pick: false,
            size: Some(size),
        });
    }
    let mut warnings = Vec::new();
    if skipped > 0 {
        warnings.push(format!(
            "{skipped} image(s) of {} left out (not downloaded, unannotated or with ignore regions)",
            manifest.id
        ));
    }
    Ok(Source {
        dir: dir.to_path_buf(),
        public: Some(Public {
            id: manifest.id.clone(),
            license: manifest.license.clone(),
        }),
        classes,
        frames,
        warnings,
        notes_known: true,
        size_floor: None,
    })
}
