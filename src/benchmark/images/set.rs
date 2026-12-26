//! A loaded image set ([`ImageSet`]): its images ([`SetImage`]) with their size, tags and ground
//! truth, where that came from ([`GroundTruth`]) and how scores against a reference model are
//! described, the resolution buckets and the scene splits.

use super::{ImageTransform, Manifest, ManifestImage, SAMPLE_ID};
use crate::benchmark::metrics::GtBox;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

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
pub(in crate::benchmark) fn relative_desc<I: IntoIterator<Item = String>>(refs: I) -> String {
    let refs: std::collections::BTreeSet<String> = refs.into_iter().collect();
    format!(
        "{RELATIVE_PREFIX}{}{RELATIVE_SUFFIX}",
        refs.into_iter().collect::<Vec<_>>().join(", ")
    )
}

/// The references a [`relative_desc`] names (None = not a pseudo-ground-truth description).
/// The trailing ", not ground truth" is optional here; [`is_relative_desc`] requires it.
pub(in crate::benchmark) fn relative_refs(desc: &str) -> Option<Vec<&str>> {
    let rest = desc.strip_prefix(RELATIVE_PREFIX)?;
    let rest = rest.strip_suffix(RELATIVE_SUFFIX).unwrap_or(rest);
    Some(rest.split(", ").collect())
}

/// `desc` is a whole [`relative_desc`] (prefix and suffix).
pub(in crate::benchmark) fn is_relative_desc(desc: &str) -> bool {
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
            None => Ok(Cow::Borrowed(super::super::DEFAULT_IMAGE)),
            Some(p) => read_limited(p, MAX_IMAGE_FILE_BYTES).map(Cow::Owned),
        }
    }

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

/// Width and height from the header of the image `path`, whose content says which kind it is, as
/// when it is decoded: a PNG named `.jpg` is an image. A file another program holds for a moment is
/// tried again, so that it is not left out of the set.
pub(super) fn image_size(path: &Path) -> image::ImageResult<(u32, u32)> {
    let file = crate::json_aside::open_retrying(path)?
        .ok_or_else(|| std::io::Error::from(std::io::ErrorKind::NotFound))?;
    image::ImageReader::new(std::io::BufReader::new(file))
        .with_guessed_format()?
        .into_dimensions()
}

pub(super) fn add_resolution_tag(tags: &mut Vec<String>, w: u32, h: u32) {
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
        let (width, height) =
            image::ImageReader::new(std::io::Cursor::new(super::super::DEFAULT_IMAGE))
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
                file: super::super::DEFAULT_IMAGE_NAME.into(),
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
        let (w, h) = image_size(path).with_context(|| format!("reading {}", path.display()))?;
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

pub(crate) fn manifest_image(i: &ManifestImage, path: PathBuf) -> SetImage {
    let (w, h) = match (i.width, i.height) {
        (Some(w), Some(h)) => (w, h),
        _ => image_size(&path).unwrap_or((0, 0)),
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

#[cfg(test)]
mod tests;
