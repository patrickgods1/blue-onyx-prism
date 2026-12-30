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
//!
//! Its parts:
//! - `set`: a loaded set ([`ImageSet`]) with its images, tags and where its ground truth came from
//!   ([`GroundTruth`]);
//! - `folder`: a user directory as a set ([`load_dir`]), its COCO and YOLO labels;
//! - `resolve`: a config's dataset references to loaded sets ([`resolve`], [`validate`]).
//!
//! This file has the manifests ([`Manifest`]) and the built-in sets.
//!
//! [`resolve`]: resolve()

use super::metrics::BBox;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

mod folder;
mod resolve;
mod set;

pub(crate) use folder::is_image;
pub use folder::{
    MAX_YOLO_CLASS_INDEX, load_dir, parse_coco, parse_yolo, parse_yolo_yaml, yolo_class_names,
};
pub use resolve::{CamerasLoaded, Resolved, resolve, resolve_with, valid_ids, validate};
pub(crate) use set::manifest_image;
pub use set::{
    GroundTruth, ImageSet, MAX_IMAGE_FILE_BYTES, RESOLUTION_BUCKETS, SCENE_KEYS, SetImage, SetKind,
    in_split, resolution_bucket, safe_file_name, scene_tag,
};
pub(super) use set::{is_relative_desc, relative_desc, relative_refs};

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

#[cfg(test)]
mod tests;
