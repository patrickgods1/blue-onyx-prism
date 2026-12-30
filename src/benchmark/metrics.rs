//! Detection accuracy: class mapping between ground truth and a model's labels, COCO-style
//! matching, AP@0.5 and AP@[0.5:0.95] (101-point interpolation), precision / recall / F1 at a
//! confidence threshold, and recall by object size. Pure functions over boxes; no runtime.
//!
//! Class mapping. Every label goes through [`canonical_label`] (lowercase; VOC/YOLO aliases such
//! as `motorbike`, `aeroplane`, `tvmonitor` become the COCO spelling). Accuracy is scored on the
//! CCTV classes ([`CCTV_CLASSES`]) the model can output, plus the class groups of
//! [`CLASS_GROUPS`]: a model with a `vehicle` class (IPcam-general, MegaDetector) is scored on
//! ground-truth car/truck/bus boxes relabelled `vehicle`, and one with an `animal` class
//! (MegaDetector) on every animal box: the COCO animals of [`ANIMAL_GROUP`] and any
//! [`WILDLIFE`] label (raccoon, fox, deer, ...; a wildlife box marked `ignore` stays an ignore
//! region, now for `animal`). Ground truth of classes the model cannot output is
//! dropped (not a miss), and so are predictions of classes outside the scored set.
//!
//! Matching follows pycocotools: detections in descending confidence order take the unmatched
//! ground-truth box of the same class with the highest IoU at or above the threshold; a
//! detection that only overlaps an `ignore` region (crowd, "other" class) is neither a true nor
//! a false positive (a COCO crowd region by intersection over the detection's area, like
//! pycocotools; other ignore regions by IoU); ignored ground truth is never a miss. AP is the mean, over the 101 recall
//! points 0, 0.01, .., 1, of the interpolated (monotone envelope) precision. The headline AP
//! ([`Summary::ap50`]) is the mean over the classes with at least [`MIN_CLASS_GT`] ground-truth
//! boxes ([`supported`], recorded in [`Summary::ap_basis`]); when none has that many, over every
//! class with ground truth. Rarer classes keep their per-class AP; the mean over every class with
//! ground truth stays in [`Summary::ap50_all`]. A set of 950 cars, 180 persons and 2 cats would
//! otherwise let the 2 cats decide a third of the number.
//!
//! False alerts per class ([`ClassAlerts`]): frames without any box of a class that still get a
//! detection of it at the threshold (see [`AlertStats`]). Only the classes an image's dataset
//! labels count on it ([`EvalImage::annotated`]): a vehicle-only set adds no frames without a
//! person, and its frames are empty when they have no vehicle.
//!
//! Threshold sweep ([`SweepImage`], [`sweep_counts`]): TP / FP / FN, precision, recall, F1,
//! F2 and false positives per image at every confidence threshold of [`SWEEP_THRESHOLDS`],
//! from one matching of the low-threshold predictions. This is exact, not an approximation:
//! greedy matching visits predictions by descending confidence, so whether a prediction is a
//! true positive (and which object it takes) depends only on the predictions at least as
//! confident as it is, all of which survive any threshold it survives. Matching the
//! predictions at or above `t` therefore gives the same outcome for each of them as matching
//! everything and keeping those at or above `t`. The same holds for the families' post-processing
//! (see `Bench::time`): greedy NMS keeps or drops a box based only on more confident boxes, and
//! the DETR top-Q selection keeps a prefix of the confidence order.
//!
//! A run with serving rules (`benchmark --served`, `--variants filters` / `verify:`) breaks that
//! prefix: an overlap rule's evidence and the verifier's candidates are the boxes at the
//! threshold, so a box can come back at a higher threshold (B2). Its predictions carry a
//! [`Window`] ([`super::served`]: the thresholds at which the service returns them), every
//! threshold test is [`PredBox::at`], and an image with windows is matched once per stretch of
//! thresholds over which the same boxes are returned ([`SweepImage::with_iou`]); the sweep's
//! steps add a prediction from its upper end and take it back below its lower one
//! ([`Breakpoints::new`], [`super::roc::FrameSteps::of_spans`]). The threshold-free AP and ROC
//! AUC of such a run rank every stored box by its confidence.
//!
//! The parts, their items re-exported here:
//!
//! - `labels`: the class names ([`canonical_label`], [`CCTV_CLASSES`], [`CLASS_GROUPS`],
//!   [`WILDLIFE`]) and how a model's labels relate to the scored classes ([`ClassMap`]).
//! - `matching`: the boxes ([`GtBox`], [`PredBox`] with its [`Window`]), their overlap, and the
//!   matching of one image ([`match_image`], [`EvalImage`]).
//! - `summary`: [`evaluate`]: AP, the counts and rates at one threshold, recall by class and size,
//!   and the false alerts ([`AlertStats`]).
//! - `sweep`: the counts at every threshold ([`SweepImage`], [`sweep_counts`], [`Breakpoints`]).

mod labels;
mod matching;
mod summary;
mod sweep;

pub use labels::{
    ANIMAL_CLASSES, ANIMAL_GROUP, CCTV_CLASSES, CLASS_GROUPS, ClassMap, SPECIES, WILDLIFE,
    canonical_label, is_vehicle_label, is_wildlife, species_class,
};
pub use matching::{
    BBox, EvalImage, GtBox, ImageMatch, MEDIUM_AREA, PredBox, SMALL_AREA, Window, area, ioa, iou,
    match_image, size_bucket,
};
pub(crate) use summary::cap;
pub use summary::{
    AlertStats, ApBasis, ClassAlerts, ClassMetrics, ClassRecall, Counts, IOU_THRESHOLDS, MAX_DETS,
    MIN_CLASS_GT, SizeRecall, Summary, average_precision, class_recall, evaluate, image_counts,
    supported,
};
#[cfg(test)]
pub use sweep::threshold_curve;
pub(crate) use sweep::union_spans;
pub use sweep::{
    AlertSample, Breakpoints, FalseAlerts, SWEEP_THRESHOLDS, SweepImage, SweepPred, SweepScope,
    ThresholdPoint, sweep_counts,
};

#[cfg(test)]
mod tests;
