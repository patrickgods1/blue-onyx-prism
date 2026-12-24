//! The record of an X-AnyLabeling export ([`RECORD_FILE`]), in the exported folder itself because
//! people move that folder: per frame a fingerprint of its labels in Review and one of the shapes
//! in its file, as they were when both last held the same ([`Entry`]: at the export, then at each
//! import). [`super::import`] tells from it which side changed since, and which boxes the file
//! showed ([`Entry::showed`]). The format is in
//! `docs/reference/file-formats.md` "X-AnyLabeling export record".
//!
//! All fingerprints are hashes of an explicit structure, not of a stored file: boxes in any order,
//! coordinates in hundredths of a pixel (what the export writes). A change to what goes into them
//! needs a new [`RECORD_VERSION`], since an old record then compares with nothing.

use super::super::{
    BoxState, LabelBox, LabelFile, Source, Status, read_regular_retrying, revision_of,
};
use super::{Rect, place_of};
use crate::model::coco::same_class;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The record's file in an exported `xanylabeling/` folder.
pub const RECORD_FILE: &str = "export-record.json";
/// Version of [`RECORD_FILE`] and of the fingerprints in it.
pub const RECORD_VERSION: u32 = 1;
/// Largest record read: [`super::MAX_IMPORT_FILES`] frames with the longest names and 40 boxes each.
pub const MAX_RECORD_BYTES: u64 = 64 * 1024 * 1024;

/// One frame of the record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    /// Fingerprint of the frame's labels ([`labels_print`]).
    labels: String,
    /// Fingerprint of its file's shapes and checked state ([`shapes_print`]).
    shapes: String,
    /// The labels were those of a reviewed frame.
    reviewed: bool,
    /// The boxes its file showed ([`shape_print`], a blank between two); None in a record written
    /// before this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shown: Option<String>,
}

impl Entry {
    /// The entry of a frame whose label file is `labels` (None = there is none; a pre-fill counts
    /// the same) and whose X-AnyLabeling file holds `rects`, `checked` or not.
    pub fn of(labels: Option<&LabelFile>, rects: &[Rect], checked: bool) -> Result<Self> {
        let reviewed = labels.is_some_and(|f| f.status == Status::Reviewed);
        // The labels of a reviewed frame are what its file shows. An import cuts them at the edge of
        // the image, so they can differ from the shapes, and they are what `showed` is asked about.
        let training = labels.filter(|_| reviewed).into_iter();
        let shown = rects
            .iter()
            .map(|(label, bbox, _, difficult)| box_key(label, bbox, *difficult))
            .chain(
                training
                    .flat_map(LabelFile::training)
                    .map(|b| box_key(&b.label, &b.bbox, b.difficult)),
            )
            .map(|b| shape_print(&b))
            .collect::<Result<BTreeSet<_>>>()?;
        Ok(Self {
            labels: labels_print(labels)?,
            shapes: shapes_print(rects, checked)?,
            reviewed,
            shown: Some(shown.into_iter().collect::<Vec<_>>().join(" ")),
        })
    }

    /// The frame was a reviewed one.
    pub fn reviewed(&self) -> bool {
        self.reviewed
    }

    /// Whether the file showed `b` as it is now; None when the record does not say.
    pub fn showed(&self, b: &LabelBox) -> Result<Option<bool>> {
        let print = shape_print(&box_key(&b.label, &b.bbox, b.difficult))?;
        let shown = self.shown.as_ref();
        Ok(shown.map(|s| s.split(' ').any(|p| p == print)))
    }

    /// The file still holds the shapes and checked state of `now`.
    pub fn same_shapes(&self, now: &Self) -> bool {
        self.shapes == now.shapes
    }

    /// The labels in Review are still those of `now`.
    pub fn same_labels(&self, now: &Self) -> bool {
        self.labels == now.labels
    }
}

/// A box as both fingerprints and [`same_result`] compare it: label, coordinates in hundredths of a
/// pixel, unsure.
type BoxKey<'a> = (&'a str, [i64; 4], bool);

#[allow(
    clippy::cast_possible_truncation,
    reason = "hundredths of a pixel fit i64; the cast saturates"
)]
fn box_key<'a>(label: &'a str, bbox: &[f32; 4], difficult: bool) -> BoxKey<'a> {
    let hundredths = bbox.map(|v| (f64::from(v) * 100.0).round() as i64);
    (label, hundredths, difficult)
}

/// Whether a person decided `b` ([`LabelBox::has_human_decision`]). A class name the pre-fill or an
/// auto-label run only brought to the class list's spelling (`motorbike` to `motorcycle`) is no
/// decision here, though retention keeps such a frame.
fn is_decided(b: &LabelBox) -> bool {
    let respelled = b.source == Source::Model
        && b.model_label
            .as_deref()
            .is_some_and(|m| same_class(m.trim(), &b.label));
    if respelled {
        let mut b = b.clone();
        b.model_label = None;
        return b.has_human_decision();
    }
    b.has_human_decision()
}

/// The fingerprint of a person's work on a frame: its status, `empty_confirmed`, the training boxes
/// of a reviewed frame and every box a person decided. No label file is the same as an unreviewed
/// one nobody worked on, so what an auto-label run writes there (pending boxes, its own dismissals
/// and parked-spot accepts, its marker, suggestions) changes nothing.
fn labels_print(f: Option<&LabelFile>) -> Result<String> {
    let none = LabelFile::default();
    let f = f.unwrap_or(&none);
    let reviewed = f.status == Status::Reviewed;
    let mut boxes: Vec<(BoxKey<'_>, &str)> = f
        .boxes
        .iter()
        .filter(|b| (reviewed && b.is_training()) || is_decided(b))
        .map(|b| {
            let state = match b.state {
                BoxState::Accepted | BoxState::Added => "label",
                BoxState::Rejected => "rejected",
                BoxState::Pending => "pending",
            };
            (box_key(&b.label, &b.bbox, b.difficult), state)
        })
        .collect();
    boxes.sort_unstable();
    print_of(&(
        RECORD_VERSION,
        "labels",
        f.status.as_str(),
        f.empty_confirmed,
        boxes,
    ))
}

/// The fingerprint of a file's boxes ([`super::rects`]) and checked state. No score: it is no edit.
fn shapes_print(rects: &[Rect], checked: bool) -> Result<String> {
    let mut boxes: Vec<BoxKey<'_>> = rects
        .iter()
        .map(|(label, bbox, _, difficult)| box_key(label, bbox, *difficult))
        .collect();
    boxes.sort_unstable();
    print_of(&(RECORD_VERSION, "shapes", checked, boxes))
}

/// The fingerprint of one box of [`Entry::shown`]: 8 hex digits tell the boxes of one frame apart,
/// and a record of many frames stays small.
fn shape_print(b: &BoxKey<'_>) -> Result<String> {
    let mut print = print_of(&(RECORD_VERSION, "shape", b))?;
    print.truncate(8);
    Ok(print)
}

/// The first 16 hex digits of the SHA-256 of `v` as JSON.
fn print_of(v: &impl Serialize) -> Result<String> {
    Ok(revision_of(Some(&serde_json::to_vec(v)?)))
}

/// Whether two label files say the same of their frame: status, `empty_confirmed` and training
/// boxes, in any order.
pub fn same_result(a: &LabelFile, b: &LabelFile) -> bool {
    fn training(f: &LabelFile) -> Vec<BoxKey<'_>> {
        let mut v: Vec<_> = f
            .training()
            .map(|b| box_key(&b.label, &b.bbox, b.difficult))
            .collect();
        v.sort_unstable();
        v
    }
    a.status == b.status && a.empty_confirmed == b.empty_confirmed && training(a) == training(b)
}

/// The record of one folder.
#[derive(Debug, Default)]
pub struct ExportRecord {
    /// A frame's [`super::super::export::flat_name`] -> its entry.
    frames: BTreeMap<String, Entry>,
    /// Holds something the file does not.
    changed: bool,
    /// Why the file there cannot be used. It is then never written over.
    unusable: Option<String>,
}

impl ExportRecord {
    /// The record in `folder`: empty when there is none (an export of an older version) or it
    /// cannot be used ([`Self::unusable`]).
    pub fn load(folder: &Path) -> Self {
        match read_regular_retrying(&folder.join(RECORD_FILE), MAX_RECORD_BYTES) {
            Ok(None) => Self::default(),
            Ok(Some(bytes)) => Self::parse(&bytes),
            Err(e) => Self::unusable_because(format!("could not be read ({e:#})")),
        }
    }

    fn parse(bytes: &[u8]) -> Self {
        #[derive(Deserialize)]
        struct Head {
            version: u32,
        }
        #[derive(Deserialize)]
        struct Stored {
            frames: BTreeMap<String, Entry>,
        }
        // The version decides first: a newer one may have another shape.
        match serde_json::from_slice::<Head>(bytes) {
            Ok(h) if h.version > RECORD_VERSION => Self::unusable_because(format!(
                "is of version {}, newer than this build understands (update Blue Onyx Prism)",
                h.version
            )),
            Ok(h) if h.version != RECORD_VERSION => Self::unusable_because(format!(
                "is of version {}, which this build does not read",
                h.version
            )),
            Err(e) => Self::unusable_because(format!("is damaged ({})", place_of(&e))),
            Ok(_) => match serde_json::from_slice::<Stored>(bytes) {
                Ok(s) => Self {
                    frames: s.frames,
                    ..Self::default()
                },
                Err(e) => Self::unusable_because(format!("is damaged ({})", place_of(&e))),
            },
        }
    }

    fn unusable_because(why: String) -> Self {
        Self {
            unusable: Some(why),
            ..Self::default()
        }
    }

    /// Why the file in the folder cannot be used, if so.
    pub fn unusable(&self) -> Option<&str> {
        self.unusable.as_deref()
    }

    pub fn get(&self, frame: &str) -> Option<&Entry> {
        self.frames.get(frame)
    }

    /// Record `entry` for `frame` (its flat name).
    pub fn set(&mut self, frame: String, entry: Entry) {
        if self.frames.get(&frame) != Some(&entry) {
            self.frames.insert(frame, entry);
            self.changed = true;
        }
    }

    /// The bytes of the file.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        #[derive(Serialize)]
        struct Out<'a> {
            version: u32,
            frames: &'a BTreeMap<String, Entry>,
        }
        let mut b = serde_json::to_vec_pretty(&Out {
            version: RECORD_VERSION,
            frames: &self.frames,
        })?;
        b.push(b'\n');
        Ok(b)
    }

    /// Write it into `folder` when it changed. A file there that could not be used stays as it is.
    pub fn save(&self, folder: &Path) -> Result<()> {
        if !self.changed || self.unusable.is_some() {
            return Ok(());
        }
        let path = folder.join(RECORD_FILE);
        crate::fsx::write_atomic(&path, &self.to_bytes()?)
            .with_context(|| format!("writing {}", path.display()))
    }
}
