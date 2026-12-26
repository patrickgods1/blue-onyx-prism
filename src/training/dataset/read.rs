//! Step 1, read: a review export or another YOLO folder ([`read_export`]) and a public set
//! ([`read_public_set`]) as a [`Source`].

use super::{Frame, Public, SCENES, Source, SplitHint, UNKNOWN, YoloBox, file_name, stem};
use crate::benchmark::images::{self, Manifest};
use crate::collect::labels::SizeFloor;
use crate::collect::labels::bulk;
use crate::collect::labels::export::{
    FRAMES_FILE, FRAMES_VERSION, FrameNotes, HARD_NEGATIVES_FILE, IGNORE_FILE, IGNORE_VERSION,
    IgnoreBox, IgnoreFile,
};
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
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

/// An image file by extension; hidden files (macOS AppleDouble `._x.jpg`) are not. The
/// benchmark loader's rule ([`crate::benchmark::images::is_image`]), so an export the benchmark
/// then reads sees the same files.
fn is_image(p: &Path) -> bool {
    p.is_file() && crate::benchmark::images::is_image(p)
}

fn images_in(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| is_image(p))
        .collect();
    v.sort();
    Ok(v)
}

/// Class names of a YOLO folder: `classes.txt`, else `data.yaml` / `dataset.yaml`.
pub fn read_classes(dir: &Path) -> Result<Vec<String>> {
    let txt = dir.join("classes.txt");
    if txt.is_file() {
        let names: Vec<String> = std::fs::read_to_string(&txt)
            .with_context(|| format!("reading {}", txt.display()))?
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
        if p.is_file() {
            return images::parse_yolo_yaml(&std::fs::read_to_string(&p)?)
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

/// Tags of every image in a `manifest.json` of the folder (or its `benchmark/`), by file name.
fn manifest_meta(dir: &Path) -> BTreeMap<String, Meta> {
    let mut out = BTreeMap::new();
    for p in [
        dir.join("manifest.json"),
        dir.join("benchmark").join("manifest.json"),
    ] {
        let Ok(text) = std::fs::read_to_string(&p) else {
            continue;
        };
        let Ok(m) = Manifest::parse(&text) else {
            continue;
        };
        for i in m.images {
            let mut meta = meta_from_tags(&i.tags);
            meta.size = i.width.zip(i.height);
            out.entry(i.file).or_insert(meta);
        }
    }
    out
}

fn list_file(dir: &Path, names: &[&str]) -> Option<BTreeSet<String>> {
    names.iter().find_map(|n| {
        let text = std::fs::read_to_string(dir.join(n)).ok()?;
        Some(
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(|l| file_name(Path::new(l)))
                .collect(),
        )
    })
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
    let bytes = match std::fs::read(&p) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(IgnoreRead::default()),
        Err(e) => return Err(e).with_context(|| format!("reading {}", p.display())),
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
    let bytes = std::fs::read(&p).ok()?;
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
    let Ok(bytes) = std::fs::read(&p) else {
        return BTreeSet::new();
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
/// without objects): its `export.json` lists the YOLO format. A file that cannot be read says
/// nothing against it. Other YOLO folders may leave out the label files of background images.
fn wrote_every_label(dir: &Path) -> bool {
    let Ok(bytes) = std::fs::read(dir.join("export.json")) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| v.get("formats")?.as_array().cloned())
        .is_none_or(|formats| formats.iter().any(|f| f == "yolo"))
}

/// Read a review export / YOLO folder (see the docs of [`super`]).
pub fn read_export(dir: &Path) -> Result<Source> {
    if !dir.is_dir() {
        bail!("dataset folder {} does not exist", dir.display());
    }
    let classes = read_classes(dir)?;
    let meta = manifest_meta(dir);
    let mut ignore = read_ignore(dir)?;
    let mut warnings = Vec::new();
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
    let split_layout = SPLIT_DIRS
        .iter()
        .any(|(d, _)| dir.join("images").join(d).is_dir());
    if split_layout {
        for (d, hint) in SPLIT_DIRS {
            let img_dir = dir.join("images").join(d);
            if !img_dir.is_dir() {
                continue;
            }
            for img in images_in(&img_dir)? {
                let label = dir
                    .join("labels")
                    .join(d)
                    .join(format!("{}.txt", stem(&img)));
                entries.push((img, label, hint));
            }
        }
    } else {
        let img_dir = if dir.join("images").is_dir() {
            dir.join("images")
        } else {
            dir.to_path_buf()
        };
        let heldout = list_file(dir, &["heldout.txt", "test.txt"]);
        for img in images_in(&img_dir)? {
            let s = stem(&img);
            let label = [
                dir.join("labels").join(format!("{s}.txt")),
                img.with_extension("txt"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .unwrap_or_else(|| dir.join("labels").join(format!("{s}.txt")));
            let hint = match &heldout {
                Some(h) if h.contains(&file_name(&img)) => SplitHint::Heldout,
                Some(_) => SplitHint::Train,
                None => SplitHint::None,
            };
            entries.push((img, label, hint));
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
    let every_label_written = wrote_every_label(dir);
    let mut missing = 0usize;
    let mut frames = Vec::with_capacity(entries.len());
    let size_floor = ignore.size_floor;
    for (img, label, split) in entries {
        let boxes = match std::fs::read_to_string(&label) {
            Ok(t) => {
                parse_labels(&t, &classes).with_context(|| format!("in {}", label.display()))?
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !every_label_written => {
                missing += 1;
                Vec::new()
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => bail!(
                "{} is missing, but this export wrote a label file for every image, so the \
                 objects of {} are lost and it would train as empty; export the frames again \
                 from the Dataset tab",
                label.display(),
                file_name(&img)
            ),
            // Unknown is not empty: its objects would train as background.
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "reading {}, so the objects of {} are unknown; check the file and its \
                         permissions, or export the frames again from the Dataset tab",
                        label.display(),
                        file_name(&img)
                    )
                });
            }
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
/// would be trained as background) are left out.
pub fn read_public_set(dir: &Path, manifest: &Manifest) -> Result<Source> {
    let mut classes: Vec<String> = Vec::new();
    let mut frames = Vec::new();
    let mut skipped = 0usize;
    for i in &manifest.images {
        let img = dir.join(&i.file);
        let Some(objects) = i.objects.as_ref().filter(|_| img.is_file()) else {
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
