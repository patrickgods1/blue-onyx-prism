//! The datasets as recorded with the results ([`ImageSetInfo`], [`ImageInfo`]): their images, tags
//! and labels, the one file an image may be served from ([`ImageSetInfo::image_path`]), and the
//! merge of a new run's sets into the saved ones ([`upsert_sets`]).

use super::super::images::{GroundTruth, ImageSet, SetKind};
use super::super::metrics::GtBox;
use super::ModelResult;
use serde::{Deserialize, Serialize};

/// One image of a dataset as recorded in the results (for the drill-down).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageInfo {
    pub file: String,
    pub width: u32,
    pub height: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Ground truth (or pseudo ground truth) used for scoring.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects: Option<Vec<GtBox>>,
    /// The scene the service computes for the frame ([`super::super::ImageRun::scene`], filled from
    /// the runs by [`BenchmarkResults::with_sets`](super::BenchmarkResults::with_sets)); None in
    /// results saved before it was recorded (the scene splits then read the manifest's tags,
    /// [`super::super::images::in_split`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<crate::image_stats::Scene>,
    /// The image's camera day (`<camera>/<date>`) on "Your cameras"
    /// ([`super::super::cameras::group_of`]); None on every other set, whose images are grouped
    /// by their tags when they are read ([`Self::group_key`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

impl ImageInfo {
    /// The camera day (`<camera>/<date>`) the image is from: its [`Self::group`], else its
    /// `camera:` and `date:` tags (held-out and exported sets); None without both, or where the
    /// camera or the date is the word the trainer writes for one it does not know: such images
    /// have nothing in common.
    pub fn camera_day(&self) -> Option<String> {
        let unknown = |t: &String| {
            t.strip_prefix("camera:")
                .or_else(|| t.strip_prefix("date:"))
                == Some(crate::training::dataset::UNKNOWN)
        };
        self.group.clone().or_else(|| {
            super::super::cameras::group_of(&self.tags).filter(|_| !self.tags.iter().any(unknown))
        })
    }

    /// The image's cross-validation group in the set `set`, on every set: its camera day (frames
    /// of one camera on one day look alike, so they stay in one fold and are drawn together), else
    /// the image itself.
    pub fn group_key(&self, set: &str) -> String {
        self.camera_day()
            .unwrap_or_else(|| format!("{set}/{}", self.file))
    }
}

/// A dataset as recorded in the results.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageSetInfo {
    pub id: String,
    #[serde(default)]
    pub title: String,
    pub kind: SetKind,
    /// Directory of the images (None for the embedded sample).
    #[serde(default)]
    pub dir: Option<std::path::PathBuf>,
    #[serde(default)]
    pub license: String,
    #[serde(default)]
    pub attribution: String,
    #[serde(default)]
    pub source: String,
    pub ground_truth: GroundTruth,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scored_labels: Option<Vec<String>>,
    pub images: Vec<ImageInfo>,
    /// "Your cameras" only: the ground-truth snapshot these results were saved with
    /// ([`super::super::cameras::snapshot::SnapshotId`]); `overlay` compares it with the file
    /// beside.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<super::super::cameras::snapshot::SnapshotId>,
    /// Set by a load whose snapshot is not the one recorded in [`Self::snapshot`]: why (the
    /// page offers a Re-score). Never written.
    #[serde(skip)]
    pub labels_stale: Option<String>,
}

impl ImageSetInfo {
    pub fn of(s: &ImageSet) -> Self {
        Self {
            snapshot: None,
            labels_stale: None,
            id: s.id.clone(),
            title: s.title.clone(),
            kind: s.kind,
            dir: s.dir.clone(),
            license: s.license.clone(),
            attribution: s.attribution.clone(),
            source: s.source.clone(),
            ground_truth: s.ground_truth.clone(),
            scored_labels: s.scored_labels.clone(),
            images: s
                .images
                .iter()
                .map(|i| ImageInfo {
                    file: i.file.clone(),
                    width: i.width,
                    height: i.height,
                    tags: i.tags.clone(),
                    objects: i.gt.clone(),
                    scene: None,
                    group: (s.id == super::super::cameras::ID)
                        .then(|| super::super::cameras::group_of(&i.tags))
                        .flatten(),
                })
                .collect(),
        }
    }

    /// The file of image `file`, when it is one of this set's images (no other path is ever
    /// served). None for the embedded sample. On "Your cameras" the name is the export's flat
    /// name of a review frame: its `<scene>/<camera>/<date>/<stem>.jpg` must parse and resolve to
    /// a regular file inside the folder ([`crate::collect::layout::resolve`]: no symlink out).
    pub fn image_path(&self, file: &str) -> Option<std::path::PathBuf> {
        if !super::super::images::safe_file_name(file)
            || !self.images.iter().any(|i| i.file == file)
        {
            return None;
        }
        let dir = self.dir.as_ref()?;
        if self.id == super::super::cameras::ID {
            let rel = crate::collect::labels::export::parse_flat_name(file)?;
            return crate::collect::layout::resolve(dir, &rel.jpg(), "jpg");
        }
        Some(dir.join(file))
    }
}

/// `sets` with each of `new` in the place of the set of the same id (else appended): the new
/// set, followed by the images of the previous one it does not hold that a run of `models`
/// still scores (`per_image` of that set; the new set's labels win for the images both hold).
pub fn upsert_sets(
    mut sets: Vec<ImageSetInfo>,
    new: Vec<ImageSetInfo>,
    models: &[ModelResult],
) -> Vec<ImageSetInfo> {
    for s in new {
        match sets.iter_mut().find(|p| p.id == s.id) {
            Some(slot) => {
                let old = std::mem::replace(slot, s);
                let scored: std::collections::HashSet<&str> = models
                    .iter()
                    .flat_map(|m| m.devices.iter())
                    .filter_map(|d| d.run.as_ref())
                    .flat_map(|r| r.per_image.iter())
                    .filter(|i| i.set == old.id)
                    .map(|i| i.file.as_str())
                    .collect();
                let have: std::collections::HashSet<String> =
                    slot.images.iter().map(|i| i.file.clone()).collect();
                slot.images.extend(
                    old.images
                        .into_iter()
                        .filter(|i| scored.contains(i.file.as_str()) && !have.contains(&i.file)),
                );
            }
            None => sets.push(s),
        }
    }
    sets
}
