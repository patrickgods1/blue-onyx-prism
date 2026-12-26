//! Benchmark image sets ("datasets"): the built-in sets pinned by the manifests in
//! `assets/bench/<id>.json` (downloaded on demand to `<data_root>/bench/<id>/`), user directories
//! (with optional COCO JSON or YOLO txt ground truth and an optional `manifest.json` with tags),
//! and the embedded sample image (always available, works offline).
//!
//! Manifest (`assets/bench/<id>.json`, also accepted as `<dir>/manifest.json`):
//!
//! ```json
//! { "id": "coco-cctv", "title": "...", "description": "...", "license": "...",
//!   "attribution": "...", "source": "https://...", "revision": "...",
//!   "images": [ { "file": "000000123.jpg", "url": "https://...", "sha256": "<hex>",
//!                 "size": 123456, "width": 640, "height": 480,
//!                 "tags": ["day", "cctv", "complexity:easy", "res:sd", "small-objects"],
//!                 "objects": [ { "label": "person", "bbox": [x_min, y_min, x_max, y_max],
//!                                "ignore": false, "crowd": false } ] } ] }
//! ```
//!
//! Optional manifest fields:
//!
//! - `"transform": "grayscale"`: every image is converted after decode (before preprocessing)
//!   to its BT.601 luma replicated to three channels ([`crate::image::RgbImage::to_gray3`]),
//!   a rough proxy for night IR monochrome. Only the pixels the model sees change: downloads,
//!   SHA-256 checks and the files on disk are those of the source images.
//! - `"images_from": "<set id>"`: the set reuses another built-in set's images and download
//!   directory (`bench/<that id>/`, resource `bench:<that id>`). An empty `images` list inherits
//!   that set's images and ground truth (`exdark-ir` = `exdark-night` + `grayscale`). A
//!   `grayscale` set's inherited images carry the scene tag `ir` instead of `night` (B9: the
//!   model sees monochrome night frames, what the service would call IR).
//!
//! `crowd` marks a COCO `iscrowd` region (it implies `ignore`; detections inside it are
//! ignored by intersection over the detection's area, like pycocotools).
//!
//! A user directory may hold just a JSON array of `images` entries in `manifest.json` (tags, and
//! `objects` as ground truth). Without ground truth a set is scored against pseudo ground truth
//! from a reference model (see `super::pseudo_ground_truth`).

use super::metrics::{BBox, GtBox};
use crate::config::DatasetRef;
use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Built-in set ids the project curates (`assets/bench/<id>.json`). An id listed here whose
/// manifest is not embedded in this build is skipped with a warning.
pub const KNOWN_SET_IDS: [&str; 5] = [
    "coco-cctv",
    "bmd45-cctv",
    "exdark-night",
    "exdark-ir",
    "nir-night",
];
/// Sets a config without a `benchmark.datasets` key runs: "Your cameras" first (the reviewed
/// frames of the folder under review, [`super::cameras`]; skipped with a note while there are
/// none), then the public sets. The night/IR sets (`exdark-ir`, `nir-night`) are opt-in: they add
/// ~68 MB of downloads and ~360 images per model.
pub const DEFAULT_SET_IDS: [&str; 4] = [
    super::cameras::ID,
    "coco-cctv",
    "bmd45-cctv",
    "exdark-night",
];
/// Id of the embedded sample image.
pub const SAMPLE_ID: &str = "sample";
/// Prefix of a user-directory dataset reference (`dir:/path/to/images`).
pub const DIR_PREFIX: &str = "dir:";
/// Subdirectory of the data root that holds downloaded sets.
pub const BENCH_DIR: &str = "bench";
/// Image file extensions picked up from directories.
pub const IMAGE_EXTENSIONS: [&str; 3] = ["jpg", "jpeg", "png"];

/// Manifests embedded in this build: `(id, json)`. The curated manifests are added here (with
/// `include_str!`) once they land in `assets/bench/`.
pub const BUILTIN_MANIFESTS: &[(&str, &str)] = &[
    (
        "coco-cctv",
        include_str!("../../assets/bench/coco-cctv.json"),
    ),
    (
        "bmd45-cctv",
        include_str!("../../assets/bench/bmd45-cctv.json"),
    ),
    (
        "exdark-night",
        include_str!("../../assets/bench/exdark-night.json"),
    ),
    (
        "exdark-ir",
        include_str!("../../assets/bench/exdark-ir.json"),
    ),
    (
        "nir-night",
        include_str!("../../assets/bench/nir-night.json"),
    ),
];

/// A per-set pixel transform applied after decode (manifest `transform`, see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageTransform {
    /// BT.601 luma replicated to three channels (an NIR monochrome proxy).
    Grayscale,
}

impl ImageTransform {
    pub fn apply(self, img: &mut crate::image::RgbImage) {
        match self {
            ImageTransform::Grayscale => img.to_gray3(),
        }
    }
}

/// One object of a manifest image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestObject {
    pub label: String,
    /// `[x_min, y_min, x_max, y_max]`, absolute pixels of the original image.
    pub bbox: BBox,
    #[serde(default)]
    pub ignore: bool,
    /// A COCO `iscrowd` region (implies `ignore`): a detection inside it is ignored by
    /// intersection over the detection's area, as pycocotools does, not by IoU.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub crowd: bool,
}

/// One image of a manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestImage {
    pub file: String,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Ground truth; None = unannotated.
    #[serde(default)]
    pub objects: Option<Vec<ManifestObject>>,
}

/// A set manifest (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Manifest {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub attribution: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub revision: String,
    /// Only these labels are scored on this set: ground truth of other labels is dropped and
    /// predictions of other labels are neither true nor false positives (a set annotated for
    /// vehicles only). None = every label.
    #[serde(default)]
    pub scored_labels: Option<Vec<String>>,
    /// Pixel transform applied to every image after decode (see the module docs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<ImageTransform>,
    /// Built-in set whose images (and download directory) this set reuses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub images_from: Option<String>,
    #[serde(default)]
    pub images: Vec<ManifestImage>,
}

impl Manifest {
    /// A full manifest object, or a bare array of images. A UTF-8 byte-order mark is skipped.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let v: serde_json::Value = serde_json::from_str(text)?;
        if v.is_array() {
            return Ok(Self {
                images: serde_json::from_value(v)?,
                ..Self::default()
            });
        }
        Ok(serde_json::from_value(v)?)
    }

    /// Total download size of the images.
    pub fn size(&self) -> u64 {
        self.images.iter().filter_map(|i| i.size).sum()
    }

    /// Every image has `objects`.
    pub fn has_ground_truth(&self) -> bool {
        !self.images.is_empty() && self.images.iter().all(|i| i.objects.is_some())
    }

    /// Id of the set whose download directory holds this set's images: `images_from`, else
    /// the set itself.
    pub fn images_set_id(&self) -> &str {
        match self.images_from.as_deref() {
            Some(s) if !s.trim().is_empty() => s.trim(),
            _ => &self.id,
        }
    }
}

/// Parse the embedded manifests and resolve `images_from` (an empty `images` list inherits the
/// source set's images). A set whose source is missing, itself borrowed, or that borrows from
/// itself is dropped with an error log.
fn parse_builtins(list: &[(&str, &str)]) -> Vec<Manifest> {
    let mut out: Vec<Manifest> = list
        .iter()
        .filter_map(|(id, json)| match Manifest::parse(json) {
            Ok(mut m) => {
                if m.id.is_empty() {
                    m.id = id.to_string();
                }
                Some(m)
            }
            Err(e) => {
                tracing::error!("embedded benchmark manifest {id} is invalid: {e:#}");
                None
            }
        })
        .collect();
    let sources: Vec<(String, Option<Vec<ManifestImage>>)> = out
        .iter()
        .map(|m| {
            (
                m.id.clone(),
                m.images_from.is_none().then(|| m.images.clone()),
            )
        })
        .collect();
    out.retain_mut(|m| {
        let Some(src) = m.images_from.clone() else {
            return true;
        };
        let found = sources
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(src.trim()) && !id.eq_ignore_ascii_case(&m.id));
        match found {
            Some((id, Some(images))) => {
                m.images_from = Some(id.clone());
                if m.images.is_empty() {
                    m.images = images.clone();
                    if m.transform == Some(ImageTransform::Grayscale) {
                        for img in &mut m.images {
                            ir_scene(&mut img.tags);
                        }
                    }
                }
                true
            }
            _ => {
                tracing::error!(
                    "embedded benchmark manifest {} takes its images from '{src}', which is not \
                     an embedded set with its own images; the set is left out",
                    m.id
                );
                false
            }
        }
    });
    out
}

/// The tags of an image made grayscale: `night` becomes `ir` (kept in place, never twice).
fn ir_scene(tags: &mut Vec<String>) {
    let has_ir = tags.iter().any(|t| t == "ir");
    let mut seen_ir = has_ir;
    tags.retain_mut(|t| {
        if t != "night" {
            return true;
        }
        if seen_ir {
            return false;
        }
        *t = "ir".to_string();
        seen_ir = true;
        true
    });
}

/// The embedded built-in manifests, parsed once.
pub fn builtin_manifests() -> &'static [Manifest] {
    static M: std::sync::OnceLock<Vec<Manifest>> = std::sync::OnceLock::new();
    M.get_or_init(|| parse_builtins(BUILTIN_MANIFESTS))
}

pub fn builtin_manifest(id: &str) -> Option<&'static Manifest> {
    builtin_manifests()
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(id.trim()))
}

/// Where a built-in set is downloaded to: `<data_root>/bench/<id>/`, or the directory of the
/// set its images come from (`images_from`).
pub fn builtin_dir(data_root: &Path, id: &str) -> PathBuf {
    let dir_id = builtin_manifest(id).map_or(id, Manifest::images_set_id);
    data_root.join(BENCH_DIR).join(dir_id)
}

/// Where the ground truth of a set came from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind", content = "reference")]
pub enum GroundTruth {
    /// None: scored against pseudo ground truth, or not at all.
    None,
    /// `objects` of the manifest.
    Manifest,
    /// COCO instances JSON.
    Coco,
    /// YOLO txt labels.
    Yolo,
    /// Detections of a reference model ("rt-detrv2-x on openvino:cpu"): relative, not ground
    /// truth.
    Pseudo(String),
}

impl GroundTruth {
    pub fn is_real(&self) -> bool {
        matches!(
            self,
            GroundTruth::Manifest | GroundTruth::Coco | GroundTruth::Yolo
        )
    }

    pub fn describe(&self) -> String {
        match self {
            GroundTruth::None => "no ground truth".into(),
            GroundTruth::Manifest => "ground truth (manifest)".into(),
            GroundTruth::Coco => "ground truth (COCO JSON)".into(),
            GroundTruth::Yolo => "ground truth (YOLO labels)".into(),
            GroundTruth::Pseudo(r) => relative_desc([r.clone()]),
        }
    }
}

/// Start of a pseudo-ground-truth description ([`relative_desc`]).
const RELATIVE_PREFIX: &str = "relative to ";
/// End of a pseudo-ground-truth description ([`relative_desc`]).
const RELATIVE_SUFFIX: &str = ", not ground truth";

/// "relative to <ref>[, <ref>...], not ground truth": the description of scores against the
/// pseudo ground truth of the reference runs `refs` ("rt-detrv2-x on openvino:cpu"), each named
/// once, sorted. Saved in results (`AccuracyReport::ground_truth`, `SearchResult::ground_truth`)
/// and read back by [`relative_refs`], so the wording is a file format.
pub(super) fn relative_desc<I: IntoIterator<Item = String>>(refs: I) -> String {
    let refs: std::collections::BTreeSet<String> = refs.into_iter().collect();
    format!(
        "{RELATIVE_PREFIX}{}{RELATIVE_SUFFIX}",
        refs.into_iter().collect::<Vec<_>>().join(", ")
    )
}

/// The references a [`relative_desc`] names (None = not a pseudo-ground-truth description).
/// The trailing ", not ground truth" is optional here; [`is_relative_desc`] requires it.
pub(super) fn relative_refs(desc: &str) -> Option<Vec<&str>> {
    let rest = desc.strip_prefix(RELATIVE_PREFIX)?;
    let rest = rest.strip_suffix(RELATIVE_SUFFIX).unwrap_or(rest);
    Some(rest.split(", ").collect())
}

/// `desc` is a whole [`relative_desc`] (prefix and suffix).
pub(super) fn is_relative_desc(desc: &str) -> bool {
    desc.starts_with(RELATIVE_PREFIX) && desc.ends_with(RELATIVE_SUFFIX)
}

/// Largest dataset image file the benchmark reads (64 MiB).
pub const MAX_IMAGE_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Read `path`, failing (with an error naming the file) when it is larger than `max` bytes.
fn read_limited(path: &Path, max: u64) -> Result<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let len = f
        .metadata()
        .with_context(|| format!("reading {}", path.display()))?
        .len();
    if len > max {
        bail!(
            "{} is {len} bytes, larger than the {max}-byte limit for benchmark images",
            path.display()
        );
    }
    let mut buf = Vec::new();
    // `take` guards against a file that grows between the size check and the read.
    f.take(max.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    if buf.len() as u64 > max {
        bail!(
            "{} is larger than the {max}-byte limit for benchmark images",
            path.display()
        );
    }
    Ok(buf)
}

/// One image of a set.
#[derive(Debug, Clone, PartialEq)]
pub struct SetImage {
    /// File name relative to the set directory.
    pub file: String,
    /// None = the embedded sample.
    pub path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    /// Manifest tags plus the derived `res:` bucket.
    pub tags: Vec<String>,
    /// Ground truth (raw labels); None = unannotated.
    pub gt: Option<Vec<GtBox>>,
}

impl SetImage {
    /// Encoded image bytes. Files larger than [`MAX_IMAGE_FILE_BYTES`] are rejected before
    /// they are read; decoding goes through `crate::image::decode` (pixel ceiling).
    pub fn bytes(&self) -> Result<Cow<'static, [u8]>> {
        match &self.path {
            None => Ok(Cow::Borrowed(super::DEFAULT_IMAGE)),
            Some(p) => read_limited(p, MAX_IMAGE_FILE_BYTES).map(Cow::Owned),
        }
    }

    /// `res:` bucket of this image.
    /// `res:` bucket: the manifest's `res:` tag when it names a known bucket, else derived from
    /// the size.
    pub fn resolution(&self) -> &'static str {
        self.tags
            .iter()
            .filter_map(|t| t.strip_prefix("res:"))
            .find_map(|r| {
                RESOLUTION_BUCKETS
                    .iter()
                    .find(|b| b.eq_ignore_ascii_case(r))
            })
            .copied()
            .unwrap_or_else(|| resolution_bucket(self.width, self.height))
    }
}

/// Resolution bucket from the long side: `sd` (up to 960 px, e.g. 640x480, 640x640), `hd` (up
/// to 1280, 720p), `fhd` (up to 1920, 1080p), `4mp+` (larger: 2560x1440 and up). The manifests
/// use the same `res:` vocabulary.
pub fn resolution_bucket(w: u32, h: u32) -> &'static str {
    match w.max(h) {
        0..=960 => "sd",
        961..=1280 => "hd",
        1281..=1920 => "fhd",
        _ => "4mp+",
    }
}

/// Bucket order for tables.
pub const RESOLUTION_BUCKETS: [&str; 4] = ["sd", "hd", "fhd", "4mp+"];

/// The scene splits (Day / Night / IR columns, the `day` / `night` / `ir` threshold curves).
pub const SCENE_KEYS: [&str; 3] = ["day", "night", "ir"];

/// The derived tag of a computed scene: `scene:day`, `scene:night`, `scene:ir` (a breakdown of
/// its own beside the manifest's tags).
pub fn scene_tag(scene: crate::image_stats::Scene) -> String {
    format!("scene:{scene}")
}

/// Whether an image is in the split `key`: for a scene split ([`SCENE_KEYS`]) its computed scene
/// when one was recorded (what the service would call the frame), else its manifest tags
/// (results saved before the scene was recorded); any other key is a manifest tag.
pub fn in_split(tags: &[String], computed: Option<crate::image_stats::Scene>, key: &str) -> bool {
    match computed {
        Some(s) if SCENE_KEYS.contains(&key) => s.as_str() == key,
        _ => tags.iter().any(|t| t == key),
    }
}

fn add_resolution_tag(tags: &mut Vec<String>, w: u32, h: u32) {
    if w > 0 && h > 0 && !tags.iter().any(|t| t.starts_with("res:")) {
        tags.push(format!("res:{}", resolution_bucket(w, h)));
    }
}

/// Kind of a dataset source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SetKind {
    Builtin,
    Dir,
    Sample,
}

/// A loaded dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageSet {
    /// `coco-cctv`, `sample`, `dir:<path>` (or the user's `name`).
    pub id: String,
    pub title: String,
    pub kind: SetKind,
    /// Directory the files are in (None for the sample).
    pub dir: Option<PathBuf>,
    pub license: String,
    pub attribution: String,
    pub source: String,
    pub ground_truth: GroundTruth,
    /// See [`Manifest::scored_labels`].
    pub scored_labels: Option<Vec<String>>,
    /// See [`Manifest::transform`]: applied to every image after decode.
    pub transform: Option<ImageTransform>,
    pub images: Vec<SetImage>,
}

impl ImageSet {
    /// The embedded sample image (no ground truth).
    pub fn sample() -> Self {
        // Header only: no decode.
        let (width, height) = image::ImageReader::new(std::io::Cursor::new(super::DEFAULT_IMAGE))
            .with_guessed_format()
            .ok()
            .and_then(|r| r.into_dimensions().ok())
            .unwrap_or((0, 0));
        let mut tags = vec!["day".to_string(), "general".to_string()];
        add_resolution_tag(&mut tags, width, height);
        Self {
            id: SAMPLE_ID.into(),
            title: "Embedded sample (dog, bicycle, car)".into(),
            kind: SetKind::Sample,
            dir: None,
            license: "public domain test image".into(),
            attribution: String::new(),
            source: String::new(),
            ground_truth: GroundTruth::None,
            scored_labels: None,
            transform: None,
            images: vec![SetImage {
                file: super::DEFAULT_IMAGE_NAME.into(),
                path: None,
                width,
                height,
                tags,
                gt: None,
            }],
        }
    }

    /// One image file (`--image`), no ground truth.
    pub fn single_file(path: &Path) -> Result<Self> {
        let (w, h) =
            image::image_dimensions(path).with_context(|| format!("reading {}", path.display()))?;
        let mut tags = Vec::new();
        add_resolution_tag(&mut tags, w, h);
        Ok(Self {
            id: path.display().to_string(),
            title: path.display().to_string(),
            kind: SetKind::Dir,
            dir: path.parent().map(Path::to_path_buf),
            license: String::new(),
            attribution: String::new(),
            source: String::new(),
            ground_truth: GroundTruth::None,
            scored_labels: None,
            transform: None,
            images: vec![SetImage {
                file: path
                    .file_name()
                    .map(|f| f.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                path: Some(path.to_path_buf()),
                width: w,
                height: h,
                tags,
                gt: None,
            }],
        })
    }

    /// A built-in set from its manifest and the files present in `dir`. Missing files are
    /// skipped (`missing` counts them).
    pub fn from_manifest(m: &Manifest, dir: &Path) -> (Self, usize) {
        let mut images = Vec::new();
        let mut missing = 0;
        for i in &m.images {
            let path = dir.join(&i.file);
            if !safe_file_name(&i.file) || !path.is_file() {
                missing += 1;
                continue;
            }
            images.push(manifest_image(i, path));
        }
        let gt = if m.has_ground_truth() {
            GroundTruth::Manifest
        } else {
            GroundTruth::None
        };
        (
            Self {
                id: m.id.clone(),
                title: if m.title.is_empty() {
                    m.id.clone()
                } else {
                    m.title.clone()
                },
                kind: SetKind::Builtin,
                dir: Some(dir.to_path_buf()),
                license: m.license.clone(),
                attribution: m.attribution.clone(),
                source: m.source.clone(),
                ground_truth: gt,
                scored_labels: m.scored_labels.clone(),
                transform: m.transform,
                images,
            },
            missing,
        )
    }

    /// Keep at most `n` images (0 = all), evenly spread over the set so every part of it (and
    /// so every kind of scene, if the set is ordered) is represented.
    pub fn limit(&mut self, n: usize) {
        let len = self.images.len();
        if n == 0 || n >= len {
            return;
        }
        // i * len / n < len for i < n.
        let picked: Vec<SetImage> = (0..n)
            .filter_map(|i| self.images.get(i * len / n).cloned())
            .collect();
        self.images = picked;
    }

    /// Images with ground truth (real or pseudo).
    pub fn annotated(&self) -> bool {
        self.images.iter().all(|i| i.gt.is_some()) && !self.images.is_empty()
    }
}

/// A plain file name (`a.jpg`): exactly one normal path component on every platform, so no
/// directories, no `.`/`..`, no drive or stream syntax (`C:x.jpg`, `a.jpg:stream`; BQ-03) and
/// no NUL.
pub fn safe_file_name(f: &str) -> bool {
    use std::path::Component;
    if f.is_empty() || f.contains(['/', '\\', ':', '\0']) {
        return false;
    }
    let mut comps = Path::new(f).components();
    matches!(
        (comps.next(), comps.next()),
        (Some(Component::Normal(n)), None) if n == f
    )
}

/// The manifest's entries by file name, built once so a folder of N files costs N lookups, not
/// N scans. A name listed twice keeps its first entry, as a linear `find` did.
fn manifest_by_file(manifest: Option<&Manifest>) -> HashMap<&str, &ManifestImage> {
    let mut map = HashMap::new();
    for i in manifest.map(|m| m.images.as_slice()).unwrap_or_default() {
        map.entry(i.file.as_str()).or_insert(i);
    }
    map
}

pub(crate) fn manifest_image(i: &ManifestImage, path: PathBuf) -> SetImage {
    let (w, h) = match (i.width, i.height) {
        (Some(w), Some(h)) => (w, h),
        _ => image::image_dimensions(&path).unwrap_or((0, 0)),
    };
    let mut tags = i.tags.clone();
    add_resolution_tag(&mut tags, w, h);
    SetImage {
        file: i.file.clone(),
        path: Some(path),
        width: w,
        height: h,
        tags,
        gt: i.objects.as_ref().map(|objs| {
            objs.iter()
                .map(|o| GtBox {
                    label: o.label.clone(),
                    bbox: o.bbox,
                    ignore: o.ignore || o.crowd,
                    crowd: o.crowd,
                })
                .collect()
        }),
    }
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
/// them or their size is unknown, duplicate COCO file names, YOLO label files with no image of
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
                let (w, h) = image::image_dimensions(&path).unwrap_or((0, 0));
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
    let mut ground_truth = if images.iter().all(|i| i.gt.is_some()) {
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
                _ => find_yolo_labels(dir, &img_dir, &images),
            };
            if let Some(l) = labels {
                warnings.extend(apply_yolo(&mut images, &l, dir)?);
                ground_truth = GroundTruth::Yolo;
            }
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

fn find_yolo_labels(dir: &Path, img_dir: &Path, images: &[SetImage]) -> Option<PathBuf> {
    let has_txt = |d: &Path| {
        images.iter().any(|i| {
            Path::new(&i.file)
                .file_stem()
                .is_some_and(|s| d.join(format!("{}.txt", s.to_string_lossy())).is_file())
        })
    };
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

/// Apply YOLO txt labels to the images of a folder. An image whose size could not be read
/// (its normalized boxes can not be placed) is left out with a warning (BQ-09). Returns
/// warnings.
fn apply_yolo(images: &mut Vec<SetImage>, labels: &Path, dir: &Path) -> Result<Vec<String>> {
    let names = yolo_class_names(&[labels, dir])?;
    let stems: std::collections::HashSet<String> = images
        .iter()
        .filter_map(|i| Path::new(&i.file).file_stem())
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    let orphans = orphan_labels(labels, &stems);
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
            "none of the images in {} could be read (e.g. {}). The files are probably damaged \
             or not JPEG/PNG; replace them.",
            dir.display(),
            unreadable.first().map_or("", String::as_str)
        );
    }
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
    if !unreadable.is_empty() {
        warnings.push(format!(
            "{} image(s) in {} could not be read (e.g. {}) and were left out of the set: their \
             YOLO boxes can not be placed without the image size. The files are probably \
             damaged; replace them.",
            unreadable.len(),
            dir.display(),
            examples(&unreadable)
        ));
    }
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
fn orphan_labels(labels: &Path, stems: &std::collections::HashSet<String>) -> Vec<String> {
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

/// Datasets resolved for a run.
#[derive(Debug, Clone, Default)]
pub struct Resolved {
    pub sets: Vec<ImageSet>,
    /// Problems that did not stop the run (sets skipped, files missing).
    pub warnings: Vec<String>,
    /// Built-in sets with no image on disk (download `bench:<id>`).
    pub not_downloaded: Vec<String>,
    /// "Your cameras" as loaded (its source and every reviewed frame's revision), for the run's
    /// ground-truth snapshot ([`super::cameras::snapshot`]); None when the run has no such set.
    pub cameras: Option<CamerasLoaded>,
}

/// What a run keeps of "Your cameras" for its snapshot.
#[derive(Debug, Clone)]
pub struct CamerasLoaded {
    pub source: super::cameras::Source,
    /// File name -> label revision of every reviewed frame (before the run's image limit).
    pub reviewed: std::collections::BTreeMap<String, String>,
}

/// Every dataset id accepted besides `dir:<path>`: `sample`, `cameras` and the built-in sets.
pub fn valid_ids() -> Vec<String> {
    let mut v = vec![SAMPLE_ID.to_string(), super::cameras::ID.to_string()];
    for id in KNOWN_SET_IDS {
        v.push(id.to_string());
    }
    for m in builtin_manifests() {
        if !v.contains(&m.id) {
            v.push(m.id.clone());
        }
    }
    v
}

fn dir_of(d: &DatasetRef, data_root: &Path) -> Option<(PathBuf, Option<PathBuf>, Option<String>)> {
    let abs = |p: PathBuf| {
        if p.is_absolute() {
            p
        } else {
            data_root.join(p)
        }
    };
    d.dir().map(|(dir, gt, name)| (abs(dir), gt.map(abs), name))
}

/// Check dataset references without loading them: ids must be known, directories must exist
/// (relative ones are under `data_root`).
pub fn validate(refs: &[DatasetRef], data_root: &Path) -> Result<()> {
    let valid = valid_ids();
    for d in refs {
        match dir_of(d, data_root) {
            Some((dir, gt, _)) => {
                if !dir.is_dir() {
                    bail!(
                        "dataset {}: directory {} does not exist",
                        d.label(),
                        dir.display()
                    );
                }
                if let Some(g) = gt
                    && !g.exists()
                {
                    bail!(
                        "dataset {}: ground truth {} does not exist",
                        d.label(),
                        g.display()
                    );
                }
            }
            None => {
                let id = d.label();
                if !valid.iter().any(|v| v.eq_ignore_ascii_case(&id)) {
                    bail!(
                        "unknown dataset '{id}'; valid ids: {}, or dir:<path> for a folder of images",
                        valid.join(", ")
                    );
                }
            }
        }
    }
    Ok(())
}

/// Load the referenced datasets, each limited to `max_images` (0 = all). Built-in sets use the
/// files present under `<data_root>/bench/<id>/`; a set with none is listed in
/// [`Resolved::not_downloaded`]. A folder that can not be loaded (no images, ground truth
/// that does not parse or matches none of its images) is skipped with a warning like a
/// missing built-in set, unless that leaves no dataset at all: then its error fails the run
/// (benchmarking the sample instead of the user's own folder would mislead; BQ-10). A set
/// whose id repeats an earlier one is skipped with a warning. When nothing is left otherwise,
/// the embedded sample is used (with a warning), so a run always has an image.
pub fn resolve(refs: &[DatasetRef], data_root: &Path, max_images: usize) -> Result<Resolved> {
    resolve_with(refs, data_root, max_images, None)
}

/// [`resolve`], with "Your cameras" ([`super::cameras::ID`]) read from `cameras` (the config's
/// review folder, [`super::cameras::Source::of`]). A folder that cannot be read, or one without
/// a reviewed frame, skips the set with a note (never an error); few frames add a
/// low-confidence warning. Without a source the set is skipped with a note.
pub fn resolve_with(
    refs: &[DatasetRef],
    data_root: &Path,
    max_images: usize,
    cameras: Option<&super::cameras::Source>,
) -> Result<Resolved> {
    validate(refs, data_root)?;
    let mut out = Resolved::default();
    let mut dir_error: Option<anyhow::Error> = None;
    for d in refs {
        let mut set = match dir_of(d, data_root) {
            Some((dir, gt, name)) => {
                // The id stays as configured (`dir:<path>` or the name).
                let id = name.unwrap_or_else(|| d.label());
                match load_dir(&dir, gt.as_deref(), Some(&id)) {
                    Ok((set, warnings)) => {
                        out.warnings
                            .extend(warnings.into_iter().map(|w| format!("dataset {id}: {w}")));
                        set
                    }
                    Err(e) => {
                        let e = e.context(format!("dataset {}", d.label()));
                        out.warnings.push(format!(
                            "{}. The folder was skipped; fix it or remove it from the \
                             benchmark datasets.",
                            format!("{e:#}").trim_end_matches('.')
                        ));
                        dir_error.get_or_insert(e);
                        continue;
                    }
                }
            }
            None => {
                let id = d.label();
                if id.eq_ignore_ascii_case(super::cameras::ID) {
                    let Some(src) = cameras else {
                        out.warnings.push(format!(
                            "{} was skipped: it needs the service's config (run with --config)",
                            super::cameras::TITLE
                        ));
                        continue;
                    };
                    match super::cameras::load(src) {
                        super::cameras::Load::Ready(l) => {
                            let l = *l;
                            out.warnings.extend(
                                l.warnings
                                    .iter()
                                    .map(|w| format!("{}: {w}", super::cameras::TITLE)),
                            );
                            out.warnings.extend(l.survey.warning());
                            out.cameras = Some(CamerasLoaded {
                                source: src.clone(),
                                reviewed: l.reviewed,
                            });
                            l.set
                        }
                        skipped => {
                            out.warnings.extend(skipped.skip_note());
                            continue;
                        }
                    }
                } else if id.eq_ignore_ascii_case(SAMPLE_ID) {
                    ImageSet::sample()
                } else if let Some(m) = builtin_manifest(&id) {
                    let (set, missing) = ImageSet::from_manifest(m, &builtin_dir(data_root, &m.id));
                    if set.images.is_empty() {
                        // A set borrowing another's images is fetched as that set.
                        let dl = m.images_set_id().to_string();
                        out.warnings.push(format!(
                            "dataset {} is not downloaded (resource bench:{dl})",
                            m.id
                        ));
                        if !out.not_downloaded.contains(&dl) {
                            out.not_downloaded.push(dl);
                        }
                        continue;
                    }
                    if missing > 0 {
                        out.warnings.push(format!(
                            "dataset {}: {missing} of {} images are not downloaded; using the {} present",
                            m.id,
                            m.images.len(),
                            set.images.len()
                        ));
                    }
                    set
                } else {
                    out.warnings.push(format!(
                        "dataset {id} is not available in this build (its manifest is not embedded)"
                    ));
                    continue;
                }
            }
        };
        if out.sets.iter().any(|s| s.id == set.id) {
            out.warnings.push(format!(
                "dataset {} is listed more than once (or two folders share the name {}); only \
                 the first was used. Give each folder dataset a distinct name.",
                set.id, set.id
            ));
            continue;
        }
        set.limit(max_images);
        out.sets.push(set);
    }
    if out.sets.is_empty()
        && let Some(e) = dir_error
    {
        return Err(e);
    }
    if out.sets.is_empty() {
        out.warnings
            .push("no dataset images available; using the embedded sample image".to_string());
        out.sets.push(ImageSet::sample());
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
