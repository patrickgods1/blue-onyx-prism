//! Review labels of a collected frame: `<stem>.labels.json` beside its sidecar (schema
//! [`LABELS_VERSION`], `docs/reference/file-formats.md` "Label file (version 1)").
//!
//! The parts of a label file itself, their items re-exported here for the callers outside:
//! - `model`: what the file holds ([`LabelFile`], [`LabelBox`]), which boxes a labelers run set aside
//!   ([`LabelBox::is_dismissed`]), the size floor ([`under_floor`]), and the cover rule both a
//!   missing-label run and the dataset check use ([`covers`], [`unjudged_reject`]);
//! - `prefill`: the pre-fill from the sidecar ([`prefill()`]; boxes of unwanted classes,
//!   [`wanted_class`], left out) and the merge of later proposals such as auto-labeler boxes
//!   ([`merge_proposals`]);
//! - `normalize`: the save-time normalisation ([`normalize()`]: clamping, pending boxes resolved, class
//!   check), and whether the auto-labeler's triage alone settles a frame ([`auto_accept_eligible`]);
//! - `store`: [`read`], [`revision`] and the atomic writes ([`write()`], [`update`], and
//!   [`write_checked`], which replaces a whole file and never loses one it could not read);
//! - `lock`: the lock every write takes, one for this process and one for the dataset folder, and the
//!   delete under it ([`unless_protected`]);
//! - `scan`: a frame of the dataset ([`Frame::resolve`], [`Frame::resolve_in`] on a walk) and the lists
//!   of label files ([`label_files`], [`scan_labels`]).
//!
//! What works on them: the review queue is in [`queue`] (its default order, Recommended, in
//! [`recommend`]), with a background index of it for the Review tab in [`index`], the bulk accept and the
//! low-score and unwanted-class rejects in [`bulk`], the YOLO / COCO / benchmark exporters in [`export`]
//! (the camera days held out for good in [`heldout`]), the X-AnyLabeling interop in [`xany`], the repeat
//! detections of fixed cameras (spot matching, per-camera history) in [`repeats`], the rejected and parked
//! spots a labelers run remembers in [`spots`], the duplicate boxes on one object (stacks, overlaps) in
//! [`stacks`], the static spots of fixed cameras (the same object labelled at one place on many frames) in
//! [`statics`], the stored suggestions for overlapping boxes in [`overlaps`] and those of the dataset check
//! in [`refine`]; the images no frame of the layout names (for the Review tab's Rescan folder) in
//! [`strays`].

pub mod bulk;
pub mod export;
pub mod heldout;
pub mod index;
pub mod need;
pub mod overlaps;
pub mod queue;
pub mod recall;
pub mod recommend;
pub mod refine;
pub mod repeats;
pub mod spots;
pub mod stacks;
pub mod statics;
pub mod strays;
pub mod xany;

mod lock;
mod model;
mod normalize;
mod prefill;
mod scan;
mod store;

#[cfg(test)]
pub(crate) use lock::DELETE_LOCK_WAIT;
pub(crate) use lock::LOCK_FILE;
pub use lock::{Removal, unless_protected};
pub use model::{
    AutoInfo, AutoRun, BoxState, COVER_INSIDE, COVER_IOU, DUP_IOU, LABELS_VERSION, LabelBox,
    LabelFile, MATCH_IOU, MAX_AUTO_RUN_CLASSES, MAX_AUTO_RUN_LEN, MAX_BOXES, MAX_DISAGREEMENT_LEN,
    MAX_FLOOR_INPUT, MAX_FLOOR_PX, MAX_LABEL_LEN, MAX_LABELERS, MIN_BOX_PX, MIN_FLOOR_INPUT,
    MIN_FLOOR_PX, Origin, ParkedMark, REST_REASON, RejectReason, ReviewPick, SizeFloor, Source,
    Status, Triage, VlmCheck, clamp_box, covers, under_floor, unjudged_reject,
};
use normalize::label_ok;
pub use normalize::{auto_accept_eligible, needs_decision, normalize, resolve_pending};
pub use prefill::{
    MergeReport, classes_version, is_hidden, map_class, merge_proposals, prefill, wanted_class,
};
pub(crate) use prefill::{best_match, rename_to_class};
pub use scan::{Frame, LabelScan, camera_label_files, label_files, scan_labels};
pub use store::{
    Checked, LABELS_SUFFIX, MAX_LABEL_FILE_BYTES, MAX_SIDECAR_BYTES, NotWritten, is_protected,
    path_of_frame, read, read_capped, read_with_revision, revision, update, write, write_checked,
};
use store::{read_regular_retrying, revision_of};

// Box geometry of `[x0, y0, x1, y1]` boxes ([`crate::geom`], one copy for the inference path and
// the labels): `iou` and `inside_share` keep their paths here (the page's twins are parity-tested
// against `labels::iou` / `labels::inside_share`).
pub(crate) use crate::geom::{area, cmp_box, proper_box};
pub use crate::geom::{inside_share, iou};

#[cfg(test)]
pub(crate) mod tests_support;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
