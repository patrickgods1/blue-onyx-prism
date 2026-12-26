//! A user directory as an image set ([`load_dir`]): its images, the tags and ground truth of its
//! `manifest.json`, else a COCO JSON ([`parse_coco`]) or YOLO label files ([`parse_yolo`]).

use super::set::{add_resolution_tag, image_size};
use super::{
    DIR_PREFIX, GroundTruth, IMAGE_EXTENSIONS, ImageSet, Manifest, ManifestImage, SetImage,
    SetKind, manifest_image,
};
use crate::benchmark::metrics::GtBox;
use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

/// The manifest's entries by file name, built once so a folder of N files costs N lookups, not
/// N scans. A name listed twice keeps its first entry, as a linear `find` did.
fn manifest_by_file(manifest: Option<&Manifest>) -> HashMap<&str, &ManifestImage> {
    let mut map = HashMap::new();
    for i in manifest.map(|m| m.images.as_slice()).unwrap_or_default() {
        map.entry(i.file.as_str()).or_insert(i);
    }
    map
}

/// An image by extension ([`IMAGE_EXTENSIONS`]); hidden files (macOS AppleDouble `._x.jpg`
/// beside every file copied to a non-APFS drive, `.DS_Store`) are not. Also the rule of the
/// training dataset's image folders, so an export the benchmark reads sees the same files.
pub(crate) fn is_image(p: &Path) -> bool {
    !p.file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with('.'))
        && p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| IMAGE_EXTENSIONS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

/// Image files directly in `dir`, sorted by name.
fn list_images(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && is_image(p))
        .collect();
    v.sort();
    Ok(v)
}

/// Load a user directory: the images in it (or in its `images/` subdirectory), tags and/or
/// ground truth from `manifest.json`, else ground truth from `gt` (a COCO JSON file, or a
/// directory of YOLO txt labels) or found automatically (`_annotations.coco.json`,
/// `annotations.json`, `instances*.json`; `labels/` or `<stem>.txt` beside the images).
/// Returns the set and warnings (images left out because the ground truth does not cover
/// them or their file does not read as an image, `objects` of a manifest that are not used because
/// other images have none, duplicate COCO file names, YOLO label files with no image of
/// their name: files without a .jpg/.jpeg/.png extension are not images here). A missing YOLO label file is an
/// image without objects; one that does not read (permissions, not UTF-8) fails the folder,
/// naming the file; a UTF-8 byte-order mark is skipped.
pub fn load_dir(
    dir: &Path,
    gt: Option<&Path>,
    name: Option<&str>,
) -> Result<(ImageSet, Vec<String>)> {
    if !dir.is_dir() {
        bail!("benchmark image directory {} does not exist", dir.display());
    }
    let mut img_dir = dir.to_path_buf();
    let mut files = list_images(dir)?;
    if files.is_empty() && dir.join("images").is_dir() {
        img_dir = dir.join("images");
        files = list_images(&img_dir)?;
    }
    if files.is_empty() {
        bail!(
            "no .jpg/.jpeg/.png images in {} (or its images/ subdirectory)",
            dir.display()
        );
    }
    let manifest = match dir.join("manifest.json") {
        p if p.is_file() => Some(
            Manifest::parse(&std::fs::read_to_string(&p)?)
                .with_context(|| format!("parsing {}", p.display()))?,
        ),
        _ => None,
    };
    let by_file = manifest_by_file(manifest.as_ref());
    let mut images = Vec::new();
    for path in files {
        let file = path
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        let entry = by_file.get(file.as_str()).copied();
        images.push(match entry {
            Some(e) => manifest_image(e, path),
            None => {
                let (w, h) = image_size(&path).unwrap_or((0, 0));
                let mut tags = Vec::new();
                add_resolution_tag(&mut tags, w, h);
                SetImage {
                    file,
                    path: Some(path),
                    width: w,
                    height: h,
                    tags,
                    gt: None,
                }
            }
        });
    }
    let mut warnings = Vec::new();
    // With the ones left out now: their label files are not without an image.
    let stems = stems_of(&images);
    warnings.extend(leave_out_unreadable(&mut images, &img_dir)?);
    let described = images.iter().filter(|i| i.gt.is_some()).count();
    let total = images.len();
    let mut ground_truth = if described == total {
        GroundTruth::Manifest
    } else {
        GroundTruth::None
    };
    if ground_truth == GroundTruth::None {
        let coco = match gt {
            Some(p) if p.is_file() => Some(p.to_path_buf()),
            Some(p) if p.is_dir() => None,
            Some(p) => bail!("ground truth {} does not exist", p.display()),
            None => find_coco(dir),
        };
        if let Some(p) = coco {
            warnings.extend(apply_coco(&mut images, &p)?);
            ground_truth = GroundTruth::Coco;
        } else {
            let labels = match gt {
                Some(p) if p.is_dir() => Some(p.to_path_buf()),
                _ => find_yolo_labels(dir, &img_dir, &stems),
            };
            if let Some(l) = labels {
                warnings.extend(apply_yolo(&mut images, &stems, &l, dir)?);
                ground_truth = GroundTruth::Yolo;
            }
        }
        if described > 0 {
            warnings.push(format!(
                "{} of {total} images have no `objects` in manifest.json, so those of the other \
                 {described} are not used: {}. To score against them, give every image `objects` \
                 (an empty list where there is nothing).",
                total - described,
                if ground_truth == GroundTruth::None {
                    "the whole set counts as not labelled"
                } else {
                    "the COCO or YOLO labels of the folder count for every image"
                }
            ));
        }
    }
    let id = match name {
        Some(n) if !n.trim().is_empty() => n.trim().to_string(),
        _ => format!("{DIR_PREFIX}{}", dir.display()),
    };
    let m = manifest.unwrap_or_default();
    let set = ImageSet {
        title: if m.title.is_empty() {
            id.clone()
        } else {
            m.title.clone()
        },
        id,
        kind: SetKind::Dir,
        dir: Some(img_dir),
        license: m.license,
        attribution: m.attribution,
        source: m.source,
        ground_truth,
        scored_labels: m.scored_labels,
        transform: m.transform,
        images,
    };
    Ok((set, warnings))
}

fn find_coco(dir: &Path) -> Option<PathBuf> {
    for n in ["_annotations.coco.json", "annotations.json"] {
        let p = dir.join(n);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("instances") && n.ends_with(".json"))
        })
        .collect();
    v.sort();
    v.into_iter().next()
}

#[derive(Deserialize)]
struct CocoFile {
    images: Vec<CocoImage>,
    #[serde(default)]
    annotations: Vec<CocoAnn>,
    categories: Vec<CocoCat>,
}
#[derive(Deserialize)]
struct CocoImage {
    id: u64,
    file_name: String,
}
#[derive(Deserialize)]
struct CocoAnn {
    image_id: u64,
    category_id: u64,
    bbox: [f32; 4],
    #[serde(default)]
    iscrowd: u8,
}
#[derive(Deserialize)]
struct CocoCat {
    id: u64,
    name: String,
}

/// Parse a COCO instances JSON into `file name -> boxes` (crowd annotations become `ignore`).
pub fn parse_coco(text: &str) -> Result<Vec<(String, Vec<GtBox>)>> {
    // Not serde's own message: it quotes the value at fault.
    let f: CocoFile = serde_json::from_str(text).map_err(|e| {
        anyhow!(
            "not a COCO instances file (line {}, column {})",
            e.line(),
            e.column()
        )
    })?;
    let cats: std::collections::HashMap<u64, &str> = f
        .categories
        .iter()
        .map(|c| (c.id, c.name.as_str()))
        .collect();
    let mut out: Vec<(String, Vec<GtBox>)> = Vec::new();
    let mut index = std::collections::HashMap::new();
    for img in &f.images {
        let base = Path::new(&img.file_name)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| img.file_name.clone());
        index.insert(img.id, out.len());
        out.push((base, Vec::new()));
    }
    for a in &f.annotations {
        let (Some(&i), Some(name)) = (index.get(&a.image_id), cats.get(&a.category_id)) else {
            continue;
        };
        let [x, y, w, h] = a.bbox;
        // `index` values are positions in `out`.
        let Some(entry) = out.get_mut(i) else {
            continue;
        };
        entry.1.push(GtBox {
            label: name.to_string(),
            bbox: [x, y, x + w, y + h],
            ignore: a.iscrowd != 0,
            crowd: a.iscrowd != 0,
        });
    }
    Ok(out)
}

/// Up to three of `files`, comma separated (warnings).
fn examples(files: &[String]) -> String {
    files.iter().take(3).cloned().collect::<Vec<_>>().join(", ")
}

/// Apply a COCO JSON to the images of a folder, matched by file name (the JSON's
/// `file_name` without folders). Images the JSON does not list are not part of the annotated
/// set and are left out (with a warning): counting their detections as false positives would
/// be wrong. A JSON that lists none of the images is an error (another split, or file names
/// that differ from the files on disk; BQ-08). Returns warnings.
fn apply_coco(images: &mut Vec<SetImage>, path: &Path) -> Result<Vec<String>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let parsed = parse_coco(&text).with_context(|| format!("in {}", path.display()))?;
    let mut warnings = Vec::new();
    let mut by_file: std::collections::HashMap<String, Vec<GtBox>> =
        std::collections::HashMap::with_capacity(parsed.len());
    let mut duplicates: Vec<String> = Vec::new();
    for (file, boxes) in parsed {
        if by_file.contains_key(&file) {
            if !duplicates.contains(&file) {
                duplicates.push(file);
            }
            continue;
        }
        by_file.insert(file, boxes);
    }
    if !duplicates.is_empty() {
        warnings.push(format!(
            "{} lists {} file name(s) more than once in different folders (e.g. {}). Images \
             are matched by file name only, so the first entry was used; give the images \
             unique file names.",
            path.display(),
            duplicates.len(),
            examples(&duplicates)
        ));
    }
    let total = images.len();
    let mut unlisted = Vec::new();
    images.retain_mut(|img| match by_file.get(&img.file) {
        Some(b) => {
            img.gt = Some(b.clone());
            true
        }
        None => {
            unlisted.push(img.file.clone());
            false
        }
    });
    if images.is_empty() {
        bail!(
            "the COCO annotations {} list none of the {total} images in the folder. They are \
             probably for another split or name the files differently (case, extension). Point \
             `gt` at the annotation file of these images.",
            path.display()
        );
    }
    if !unlisted.is_empty() {
        warnings.push(format!(
            "{} of {total} images are not listed in the COCO annotations {} (e.g. {}) and were \
             left out of the set. They may be unannotated or the file names differ; add them \
             to the annotations to score them.",
            unlisted.len(),
            path.display(),
            examples(&unlisted)
        ));
    }
    Ok(warnings)
}

/// The folder of the YOLO labels: one with a label file of any image. `stems`: of every image in
/// the folder, the ones left out of the set too, whose labels still say that it is labelled.
fn find_yolo_labels(dir: &Path, img_dir: &Path, stems: &HashSet<String>) -> Option<PathBuf> {
    let has_txt = |d: &Path| stems.iter().any(|s| d.join(format!("{s}.txt")).is_file());
    [dir.join("labels"), img_dir.to_path_buf()]
        .into_iter()
        .find(|d| d.is_dir() && has_txt(d))
}

/// YOLO class names: `classes.txt` (one per line) or `data.yaml` / `dataset.yaml` (`names` list
/// or index map) in any of `dirs`; else COCO-80.
pub fn yolo_class_names(dirs: &[&Path]) -> Result<Vec<String>> {
    for d in dirs {
        let txt = d.join("classes.txt");
        if txt.is_file() {
            let text = std::fs::read_to_string(&txt)?;
            // A UTF-8 byte-order mark is not part of the first name.
            return Ok(text
                .strip_prefix('\u{feff}')
                .unwrap_or(&text)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect());
        }
        for y in ["data.yaml", "dataset.yaml"] {
            let p = d.join(y);
            if p.is_file() {
                return parse_yolo_yaml(&std::fs::read_to_string(&p)?)
                    .with_context(|| format!("parsing {}", p.display()));
            }
        }
    }
    Ok(crate::model::classes::coco80())
}

/// Largest class index accepted in a YOLO `names:` map.
pub const MAX_YOLO_CLASS_INDEX: u64 = 10_000;

/// `names:` of a YOLO dataset YAML, as a list or an `index: name` map. A map index above
/// [`MAX_YOLO_CLASS_INDEX`] or above 4x the entry count (at least 16) is an error.
pub fn parse_yolo_yaml(text: &str) -> Result<Vec<String>> {
    let v = crate::model::classes::parse_yaml(text)?;
    let names = v.get("names").context("no `names` in the dataset YAML")?;
    if let Some(seq) = names.as_sequence() {
        return Ok(seq
            .iter()
            .map(|n| n.as_str().unwrap_or_default().to_string())
            .collect());
    }
    if let Some(map) = names.as_mapping() {
        let mut pairs: Vec<(u64, String)> = map
            .iter()
            .filter_map(|(k, v)| Some((k.as_u64()?, v.as_str()?.to_string())))
            .collect();
        pairs.sort();
        // Validate the largest index before allocating: the list is sized by it.
        let max_index = pairs.last().map_or(0, |p| p.0);
        let bound = MAX_YOLO_CLASS_INDEX.min((pairs.len() as u64).saturating_mul(4).max(16));
        if max_index > bound {
            bail!(
                "a class index in `names` is too large ({} entries; at most {bound} allowed)",
                pairs.len()
            );
        }
        let len = usize::try_from(max_index)
            .ok()
            .and_then(|m| m.checked_add(1))
            .context("class index out of range")?;
        let mut out = vec![String::new(); len];
        for (i, n) in pairs {
            if let Some(slot) = usize::try_from(i).ok().and_then(|i| out.get_mut(i)) {
                *slot = n;
            }
        }
        return Ok(out);
    }
    bail!("`names` must be a list or a map")
}

/// How far outside [0, 1] a normalized YOLO value may be (float noise of exporters) before it
/// is an error; values within it are clamped.
const YOLO_TOLERANCE: f32 = 1e-3;

/// Parse one YOLO label file into boxes for a `w x h` image: `class cx cy w h` (normalized),
/// or a YOLO segmentation polygon `class x1 y1 x2 y2 x3 y3 ...` (normalized, at least three
/// points), taken as its bounding box. Every value must be a finite number in [0, 1]; errors
/// name the line and the value's place, never its text (BQ-09).
pub fn parse_yolo(text: &str, names: &[String], w: u32, h: u32) -> Result<Vec<GtBox>> {
    let (w, h) = (w as f32, h as f32);
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let n = n + 1;
        let f: Vec<&str> = line.split_whitespace().collect();
        let Some((c, values)) = f.split_first() else {
            continue;
        };
        let cls: usize = c
            .parse()
            .map_err(|_| anyhow!("line {n}: the class is not a number"))?;
        let v = values
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let x: f32 = s
                    .parse()
                    .map_err(|_| anyhow!("line {n}: value {} is not a number", i + 1))?;
                if !x.is_finite() || !(-YOLO_TOLERANCE..=1.0 + YOLO_TOLERANCE).contains(&x) {
                    bail!(
                        "line {n}: value {} is not a normalized coordinate (YOLO labels hold \
                         values in 0..1, relative to the image size)",
                        i + 1
                    );
                }
                Ok(x.clamp(0.0, 1.0))
            })
            .collect::<Result<Vec<f32>>>()?;
        let bbox = match v.as_slice() {
            [cx, cy, bw, bh] => {
                let (cx, cy, bw, bh) = (cx * w, cy * h, bw * w, bh * h);
                [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
            }
            pts if pts.len() >= 6 && pts.len() % 2 == 0 => {
                let xs = pts.iter().step_by(2);
                let ys = pts.iter().skip(1).step_by(2);
                let (x0, x1) = xs.fold((1f32, 0f32), |(a, b), &x| (a.min(x), b.max(x)));
                let (y0, y1) = ys.fold((1f32, 0f32), |(a, b), &y| (a.min(y), b.max(y)));
                [x0 * w, y0 * h, x1 * w, y1 * h]
            }
            _ => bail!(
                "line {n}: expected `class cx cy w h` or a polygon `class x1 y1 x2 y2 x3 y3 \
                 ...`, found {} values",
                v.len()
            ),
        };
        let label = names
            .get(cls)
            .cloned()
            .unwrap_or_else(|| format!("class{cls}"));
        out.push(GtBox {
            label,
            bbox,
            ignore: false,
            crowd: false,
        });
    }
    Ok(out)
}

/// The file names of `images` without their extension: what a YOLO label file is named after.
fn stems_of(images: &[SetImage]) -> HashSet<String> {
    images
        .iter()
        .filter_map(|i| Path::new(&i.file).file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .collect()
}

/// Leave out the images whose size could not be read, with a warning: one of them would fail the
/// run on every device, and YOLO boxes cannot be placed without it (BQ-09). An image whose manifest
/// entry gives the size is not looked at. An error when none is left.
fn leave_out_unreadable(images: &mut Vec<SetImage>, dir: &Path) -> Result<Option<String>> {
    let total = images.len();
    let mut unreadable = Vec::new();
    images.retain(|img| {
        let ok = img.width > 0 && img.height > 0;
        if !ok {
            unreadable.push(img.file.clone());
        }
        ok
    });
    if images.is_empty() {
        bail!(
            "none of the images in {} could be read (e.g. {}). Check that they open as JPEG or PNG \
             and that this account may read them.",
            dir.display(),
            unreadable.first().map_or("", String::as_str)
        );
    }
    Ok((!unreadable.is_empty()).then(|| {
        format!(
            "{} of {total} images in {} could not be read (e.g. {}) and were left out of the set. \
             Check that they open as JPEG or PNG and that this account may read them.",
            unreadable.len(),
            dir.display(),
            examples(&unreadable)
        )
    }))
}

/// Apply YOLO txt labels to the images of a folder. `stems`: of every image in it, the ones left
/// out of `images` too. Returns warnings.
fn apply_yolo(
    images: &mut [SetImage],
    stems: &HashSet<String>,
    labels: &Path,
    dir: &Path,
) -> Result<Vec<String>> {
    let names = yolo_class_names(&[labels, dir])?;
    let orphans = orphan_labels(labels, stems);
    for img in images.iter_mut() {
        let stem = Path::new(&img.file)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let p = labels.join(format!("{stem}.txt"));
        // No label file: an image without objects. A file that is there but does not read
        // (no permission, not UTF-8, e.g. UTF-16 from Notepad) fails the folder rather than
        // scoring every detection on the frame as a false positive (QA-030).
        let text = match std::fs::read_to_string(&p) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => {
                return Err(e).with_context(|| {
                    format!(
                        "reading the YOLO label file {}: save it as plain text (UTF-8) the \
                         service can read, or remove it if the image has no objects",
                        p.display()
                    )
                });
            }
        };
        // A UTF-8 byte-order mark (some Windows editors write one) is not part of line 1.
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        img.gt = Some(
            parse_yolo(text, &names, img.width, img.height)
                .with_context(|| format!("in {}", p.display()))?,
        );
    }
    let mut warnings = Vec::new();
    if !orphans.is_empty() {
        warnings.push(format!(
            "{} YOLO label file(s) in {} have no .jpg/.jpeg/.png image of the same name in the \
             folder (e.g. {}): those frames are not part of the set. An image whose name lost \
             its extension is not read; give it back its .jpg/.jpeg/.png extension, or remove \
             the label file.",
            orphans.len(),
            labels.display(),
            examples(&orphans)
        ));
    }
    Ok(warnings)
}

/// The YOLO label files in `labels` whose stem names none of `stems` (the folder's images),
/// sorted (QA-063: a frame whose name lost its extension is otherwise left out without a word).
/// A label file is a `.txt` that is empty (a frame with no objects) or whose lines all hold five
/// numbers; `classes.txt`, hidden files and other text (notes beside the images) are not.
fn orphan_labels(labels: &Path, stems: &HashSet<String>) -> Vec<String> {
    let Ok(rd) = std::fs::read_dir(labels) else {
        return Vec::new();
    };
    let looks_like_yolo = |p: &Path| {
        std::fs::read_to_string(p).is_ok_and(|t| {
            t.trim_start_matches('\u{feff}')
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .all(|l| {
                    let f: Vec<&str> = l.split_whitespace().collect();
                    f.len() >= 5 && f.iter().all(|x| x.parse::<f64>().is_ok())
                })
        })
    };
    let mut out: Vec<String> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let Some(name) = p.file_name().map(|n| n.to_string_lossy()) else {
                return false;
            };
            !name.starts_with('.')
                && !name.eq_ignore_ascii_case("classes.txt")
                && p.extension()
                    .is_some_and(|e| e.to_string_lossy().eq_ignore_ascii_case("txt"))
                && p.file_stem()
                    .is_some_and(|s| !stems.contains(s.to_string_lossy().as_ref()))
                && p.is_file()
                && looks_like_yolo(p)
        })
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    out.sort();
    out
}

#[cfg(test)]
mod tests;
