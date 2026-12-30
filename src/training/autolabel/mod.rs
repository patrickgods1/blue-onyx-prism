//! Auto-labelling (`blue-onyx-prism train autolabel`, the Auto-label tab's
//! buttons; docs/training/autolabel.md): proposals for the frames of the dataset folder,
//! written into their label files as pending `source: auto` boxes the reviewer accepts or
//! rejects. Two modes:
//!
//! - **Labelers** (default): `scripts/autolabel.py` in the training environment runs
//!   MM-Grounding-DINO or, in its seat, SAM 3 ([`AutolabelRequest::sam3`], gated) (open vocabulary,
//!   prompts from `collect.classes` plus `training.synonyms`), RF-DETR L (COCO classes) and fuses
//!   them (WBF), then asks Qwen3-VL "is there a real <label>" about each box above a score and ranks animal species
//!   with SigLIP 2. The service triages every box ([`triage`]): `accept` only when both labelers
//!   agree at a score of at least 0.6 and no check objects; night person / animal boxes, SAM 3
//!   boxes and boxes only MegaDetector found always `review`. Night and IR frames also get an
//!   enhanced view and, opt-in, MegaDetector v6 ([`night`]).
//! - **A model** (`--with-model <id>`, any model of [`models`]: configured, a local file, or a
//!   catalog model the run downloads or exports first and adds to the config disabled): the
//!   service's own inference path (the benchmark pipeline: decode, preprocess, infer,
//!   postprocess) labels the frames on the model's device or the run's `device`; its labels are
//!   mapped onto the class list ([`triage::map_label`]); its boxes are `review`, or `accept` at a
//!   pre-accept score (`model_accept_score`; night person / animal boxes stay `review`). By
//!   default it labels unreviewed frames (first-pass labelling); with `status=any` it is the
//!   self-training loop: frames whose reviewed labels it disagrees with (a new box, a missed
//!   box, a class change at IoU 0.5) go back to review with a `disagreement` note, which the
//!   Review queue sorts first. With `missing_only` it looks for real objects without a label on
//!   reviewed frames and nothing else: frames the model trained on are left out
//!   ([`trained_frames`]), only a new object reopens a frame ([`triage::apply_missing`]), no
//!   `auto_run` marker is written (several models can run in turn, and a rerun re-detects). With
//!   [`AutolabelRequest::missing_unreviewed`] (the default) it also proposes on the unreviewed
//!   frames it never trained or validated on, as a labeler: pending `auto` boxes and votes, so the
//!   model counts in labeler agreement there too.
//!
//! The service owns every label-file write ([`crate::collect::labels::merge_proposals`],
//! [`triage::apply_missing`]); the Python side only returns proposals as JSONL. Nothing is accepted
//! automatically, and hard negatives come from the reviewer: `apply_missing` removes rejected boxes
//! only when no reviewer judged them.
//!
//! This file has the limits, the class names with their prompts, and the classes of a run. The
//! parts:
//!
//! - [`catalog`]: the class catalog of the Review tab's picker, [`catalog::coco_class`] and
//!   the classes the enabled models report.
//! - [`triage`]: pure: the triage rule, proposals to label boxes, the re-label disagreement.
//! - [`models`]: the models a run can use (`GET /v1/autolabel/models`) and how a chosen one
//!   becomes a (disabled) config entry.
//! - [`relabel`]: detection with a model of the config in this process.
//! - [`job`]: the stage machine ([`AutolabelJob`], a [`super::task::Task`]).
//! - [`preview`]: what a run would do, from its own first stage ([`preview_autolabel`]).
//! - [`night`]: night and IR frames: the enhanced view, MegaDetector v6, their marker.
//! - [`memory`]: the labelers' GPU memory: options a card cannot hold are refused, a card short
//!   of free memory is warned about.
//! - `filter`: which frames a run labels ([`FrameFilter`]).
//! - `request`: what to label how ([`AutolabelRequest`]): the options, their defaults and checks.
//! - `plan`: a request made into a job ([`plan_autolabel`], [`plan_after_import`]) with its gates
//!   (GPU, weights, licence), and the preview of one.
//! - `seen`: the frames a model trained and validated on ([`trained_frames`], [`seen_frames`]).

pub mod catalog;
mod filter;
pub mod job;
pub mod memory;
pub mod models;
pub mod night;
mod plan;
pub mod preview;
pub mod relabel;
mod request;
mod seen;
pub mod triage;

pub use filter::FrameFilter;
pub use job::AutolabelJob;
#[cfg(test)]
use plan::follow_import;
pub use plan::{
    NO_NEW_FRAMES, commit_note, commit_preview, gpu_notes, plan_after_import, plan_autolabel,
    preview_autolabel,
};
pub use request::{
    AutolabelRequest, GdinoSize, SAM3_THRESHOLD, SUGGESTED_VLM_MIN_SCORE, VLM_BATCH, VLM_SAMPLE,
    VlmSize,
};
pub(crate) use seen::no_training_record;
pub use seen::{Seen, frame_of_file, seen_frames, trained_frames};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default most frames of one run.
pub const DEFAULT_LIMIT: usize = 200;
/// Most frames of one run.
pub const MAX_LIMIT: usize = 20_000;
/// Threshold of a `missing_only` run that leaves it at [`models::DEFAULT_THRESHOLD`]: every box it
/// proposes reopens a reviewed frame, so it should be a sure one.
pub const MISSING_THRESHOLD: f32 = 0.5;
/// Most unreviewed frames a `missing_only` run labels ([`AutolabelRequest::missing_unreviewed`]),
/// taken after the reviewed and sent-back frames, which keep `limit` to themselves: unreviewed frames
/// are most of a folder (tens of thousands), and 2,000 of them is a few minutes for a model on a GPU
/// and about half an hour for RF-DETR L on a CPU (about 1 s a frame), so a large folder neither
/// pushes the reviewed frames out nor turns a missing-labels check into a day's run.
/// `--missing-unreviewed-limit` changes it for one run.
pub const MISSING_UNREVIEWED_LIMIT: usize = 2_000;

/// Prompt phrases of the default classes (`training.synonyms` adds or replaces entries).
pub const DEFAULT_SYNONYMS: [(&str, &[&str]); 14] = [
    ("person", &["person", "pedestrian"]),
    ("car", &["car", "van", "pickup truck"]),
    ("truck", &["truck", "lorry"]),
    ("bicycle", &["bicycle"]),
    ("motorcycle", &["motorcycle", "scooter"]),
    ("dog", &["dog"]),
    ("cat", &["cat"]),
    ("raccoon", &["raccoon"]),
    ("opossum", &["opossum", "Virginia opossum"]),
    ("skunk", &["skunk"]),
    ("fox", &["fox", "red fox"]),
    ("deer", &["deer", "white-tailed deer"]),
    ("squirrel", &["squirrel"]),
    ("bird", &["bird"]),
];

/// Vehicle class names (the VLM check expects "vehicle").
const VEHICLES: [&str; 9] = [
    "car",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
    "train",
    "boat",
    "airplane",
    "van",
];

/// Animal class names (the VLM check expects "animal"; SigLIP ranks them; at night always
/// reviewed).
const ANIMALS: [&str; 33] = [
    "dog", "cat", "raccoon", "opossum", "skunk", "fox", "deer", "squirrel", "bird", "horse",
    "sheep", "cow", "bear", "coyote", "rabbit", "hare", "badger", "boar", "wolf", "elephant",
    "zebra", "giraffe", "animal", "mouse", "rat", "goat", "chicken", "duck", "goose", "owl",
    "bobcat", "cougar", "moose",
];

/// What the VLM answer of a class is checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Person,
    Vehicle,
    Animal,
    /// Any other class: no VLM check, no species ranking.
    Object,
}

impl Category {
    pub fn of(label: &str) -> Self {
        let l = label.trim().to_ascii_lowercase();
        if l == "person" {
            Category::Person
        } else if VEHICLES.contains(&l.as_str()) {
            Category::Vehicle
        } else if ANIMALS.contains(&l.as_str()) {
            Category::Animal
        } else {
            Category::Object
        }
    }
}

/// The prompt phrases of `classes`: `overrides` (`training.synonyms`) first, else the defaults,
/// else the class name itself.
pub fn synonyms(
    classes: &[String],
    overrides: &BTreeMap<String, Vec<String>>,
) -> BTreeMap<String, Vec<String>> {
    classes
        .iter()
        .map(|c| {
            let v = overrides
                .get(c)
                .filter(|v| !v.is_empty())
                .cloned()
                .or_else(|| {
                    DEFAULT_SYNONYMS
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(c))
                        .map(|(_, v)| v.iter().map(|s| (*s).to_string()).collect())
                })
                .unwrap_or_else(|| vec![c.clone()]);
            (c.clone(), v)
        })
        .collect()
}

/// The accelerator previews see in tests ([`preview_accelerator`](plan::preview_accelerator)): per
/// thread, so a test that sets it changes nothing for the others (route tests run the preview on
/// other threads and see none).
#[cfg(test)]
pub(crate) mod tests_gpu {
    use super::super::capability::Accelerator;
    use std::cell::RefCell;

    thread_local! {
        static GPU: RefCell<Option<Accelerator>> = const { RefCell::new(None) };
    }

    pub(crate) fn get() -> Option<Accelerator> {
        GPU.with(|g| g.borrow().clone())
    }

    /// Set (or clear) it for this thread.
    pub(crate) fn set(a: Option<Accelerator>) {
        GPU.with(|g| *g.borrow_mut() = a);
    }
}

/// The classes of a run: `requested` (None or empty = every class of `review_classes`), each
/// matched case-insensitively to a class of `review_classes` (`collect.classes`) and given its
/// spelling there, once each, in `review_classes` order. A class outside the list is refused: the
/// reviewer could not accept its boxes.
pub fn run_classes(review_classes: &[String], requested: Option<&[String]>) -> Result<Vec<String>> {
    if review_classes.is_empty() {
        bail!("no classes: set collect.classes (Dataset tab, Classes)");
    }
    let Some(req) = requested.filter(|r| r.iter().any(|c| !c.trim().is_empty())) else {
        return Ok(review_classes.to_vec());
    };
    let unknown: Vec<&str> = req
        .iter()
        .map(|c| c.trim())
        .filter(|c| !c.is_empty() && !review_classes.iter().any(|r| r.eq_ignore_ascii_case(c)))
        .collect();
    if !unknown.is_empty() {
        bail!(
            "class(es) {} are not in collect.classes ({}); add them to the class list first \
             (Dataset tab, Classes)",
            unknown.join(", "),
            review_classes.join(", ")
        );
    }
    Ok(review_classes
        .iter()
        .filter(|r| req.iter().any(|c| c.trim().eq_ignore_ascii_case(r)))
        .cloned()
        .collect())
}

/// A run's `classes` ([`run_classes`]) without those of `hidden` (`collect.hidden_classes`: the
/// reviewer does not want their boxes, so a run neither looks for them nor writes them). An
/// error when nothing is left.
pub fn without_hidden(classes: Vec<String>, hidden: &[String]) -> Result<Vec<String>> {
    let (gone, kept): (Vec<String>, Vec<String>) = classes
        .into_iter()
        .partition(|c| crate::collect::labels::is_hidden(c, hidden));
    if kept.is_empty() {
        bail!(
            "class(es) {} are marked \"don't want\" in Review (collect.hidden_classes); untick it \
             for a class to label (Dataset tab, Classes) or pick another class",
            gone.join(", ")
        );
    }
    if !gone.is_empty() {
        tracing::info!(
            classes = %gone.join(", "),
            "auto-label: unwanted (hidden) classes left out of the run"
        );
    }
    Ok(kept)
}

/// The status filter of a run that does not name one: `unreviewed` for the labelers and for a
/// model (first-pass labelling); self-training over reviewed frames is an explicit `status=any`
/// (the Train tab's preset).
pub fn default_status(_with_model: bool) -> &'static str {
    "unreviewed"
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
