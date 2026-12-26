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

use super::roc::{FrameRates, FrameSample, FrameSteps, frame_samples};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Classes the accuracy score is computed on (COCO spelling), when the model has them.
pub const CCTV_CLASSES: [&str; 10] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "dog",
    "cat",
    "bird",
    "horse",
];

/// Model labels that stand for several ground-truth classes. `animal` also takes every
/// [`WILDLIFE`] label (see [`ClassMap::gt_class`]).
pub const CLASS_GROUPS: [(&str, &[&str]); 2] = [
    ("vehicle", &["car", "truck", "bus"]),
    ("animal", &ANIMAL_GROUP),
];

/// The COCO animal classes a model's `animal` label stands for (MegaDetector's animal class
/// covers every animal, birds included).
pub const ANIMAL_GROUP: [&str; 10] = [
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
];

/// Fine-grained model labels that stand for one scored class: a label any of whose words
/// (split on spaces and hyphens) is listed counts as that class. ipcam-bird labels bird
/// species ("Blue Jay", "Eastern Screech-Owl", ...); "Purple Squirrel" matches nothing.
pub const SPECIES: [(&str, &[&str]); 1] = [(
    "bird",
    &[
        "bird",
        "blackbird",
        "bluebird",
        "bunting",
        "cardinal",
        "chickadee",
        "crow",
        "dove",
        "duck",
        "eagle",
        "falcon",
        "finch",
        "flicker",
        "goldfinch",
        "goose",
        "grackle",
        "gull",
        "hawk",
        "heron",
        "hummingbird",
        "jay",
        "junco",
        "kestrel",
        "magpie",
        "mockingbird",
        "nuthatch",
        "oriole",
        "owl",
        "parrot",
        "pigeon",
        "robin",
        "sparrow",
        "starling",
        "swallow",
        "tanager",
        "thrush",
        "towhee",
        "warbler",
        "woodpecker",
        "wren",
    ],
)];

/// The scored class a fine-grained label belongs to ([`SPECIES`]), if any.
pub fn species_class(label: &str) -> Option<&'static str> {
    let l = canonical_label(label);
    let words: Vec<&str> = l.split([' ', '-']).filter(|w| !w.is_empty()).collect();
    SPECIES
        .iter()
        .find(|(_, names)| words.iter().any(|w| names.contains(w)))
        .map(|(class, _)| *class)
}

/// Words of animal labels that are not COCO classes (camera-trap wildlife: CCT, ENA24, NACTI),
/// matched like [`SPECIES`]. A ground-truth box of one that the model cannot score is an
/// ignore region for the model's [`ANIMAL_CLASSES`] (see [`ClassMap::wildlife_ignore`]): a COCO
/// model that calls a raccoon a cat is neither right nor wrong, while a `person` box on it is
/// still a false positive.
pub const WILDLIFE: [&str; 40] = [
    "animal",
    "armadillo",
    "badger",
    "bear",
    "beaver",
    "boar",
    "bobcat",
    "chipmunk",
    "cottontail",
    "cougar",
    "coyote",
    "deer",
    "elk",
    "ermine",
    "fox",
    "groundhog",
    "hare",
    "jackrabbit",
    "javelina",
    "lion",
    "lynx",
    "marmot",
    "marten",
    "mink",
    "moose",
    "opossum",
    "otter",
    "peccary",
    "porcupine",
    "possum",
    "puma",
    "rabbit",
    "raccoon",
    "rodent",
    "skunk",
    "squirrel",
    "weasel",
    "wolf",
    "wolverine",
    "woodchuck",
];

/// COCO animal classes a detector may report for a [`WILDLIFE`] animal (`bear` too: a model
/// scored on bears is scored on bear ground truth and gets no regions for it).
pub const ANIMAL_CLASSES: [&str; 7] = ["dog", "cat", "bird", "horse", "sheep", "cow", "bear"];

/// `label` names a [`WILDLIFE`] animal (any of its words, split on spaces and hyphens; COCO's
/// `teddy bear` is not one). `bear` is listed so a COCO model without the `bear` class in its
/// scored set treats a black bear like other wildlife.
pub fn is_wildlife(label: &str) -> bool {
    let l = canonical_label(label);
    l != "teddy bear"
        && l.split([' ', '-'])
            .any(|w| !w.is_empty() && WILDLIFE.contains(&w))
}

/// IoU thresholds of AP@[0.5:0.95].
pub const IOU_THRESHOLDS: [f32; 10] = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
/// Detections kept per image and class for AP (COCO `maxDets`).
pub const MAX_DETS: usize = 100;
/// COCO object-size buckets (box area in original-image pixels): small < 32^2 <= medium < 96^2.
pub const SMALL_AREA: f32 = 32.0 * 32.0;
pub const MEDIUM_AREA: f32 = 96.0 * 96.0;

/// A class counts in a class average (AP, F-scores, frame ROC AUC, the trainer's checkpoint choice)
/// only with at least this many ground-truth boxes in the evaluated set. With fewer, one box moves
/// the class by more than 5 points, and a class of 1-7 boxes (a dog, a cat, a bicycle) would
/// weigh as much as hundreds of persons. Twin: `MIN_CLASS_BOXES` in `scripts/train_model.py`.
pub const MIN_CLASS_GT: usize = 20;

/// The indexes of the classes a class average is taken over: those with at least `min`
/// ground-truth boxes; when none has, every class with ground truth and `true` (fell back).
/// Twin: `supported_rows` in `scripts/train_model.py`.
pub fn supported(gts: &[usize], min: usize) -> (Vec<usize>, bool) {
    let with = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
        gts.iter()
            .enumerate()
            .filter(|&(_, &n)| keep(n))
            .map(|(i, _)| i)
            .collect()
    };
    let strong = with(&|n| n >= min.max(1));
    if strong.is_empty() {
        (with(&|n| n > 0), true)
    } else {
        (strong, false)
    }
}

/// Which classes a class average was taken over ([`supported`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApBasis {
    /// The [`MIN_CLASS_GT`] in force.
    pub min_gt: usize,
    /// The averaged classes.
    pub classes: Vec<String>,
    /// No class reached `min_gt`: every class with ground truth was averaged.
    #[serde(default)]
    pub fell_back: bool,
}

impl ApBasis {
    /// The basis of `names` with ground-truth counts `gts` (same order).
    pub fn of(names: &[&str], gts: &[usize]) -> (Self, Vec<usize>) {
        let (idx, fell_back) = supported(gts, MIN_CLASS_GT);
        let basis = ApBasis {
            min_gt: MIN_CLASS_GT,
            classes: idx
                .iter()
                .filter_map(|&i| names.get(i).map(|n| n.to_string()))
                .collect(),
            fell_back,
        };
        (basis, idx)
    }

    /// What the average covers, in plain words: `over car, person (>= 20 objects each)`, or
    /// `every class: none had 20 objects` (CLI, reports, the page's tooltips say the same).
    pub fn describe(&self) -> String {
        if self.fell_back {
            format!("every class: none had {} objects", self.min_gt)
        } else {
            format!(
                "over {} (\u{2265} {} objects each)",
                self.classes.join(", "),
                self.min_gt
            )
        }
    }
}

/// Lowercase, trimmed, with VOC/YOLO spellings mapped to COCO's.
pub fn canonical_label(label: &str) -> String {
    let l = label.trim().to_ascii_lowercase().replace('_', " ");
    match l.as_str() {
        "motorbike" => "motorcycle",
        "aeroplane" => "airplane",
        "tvmonitor" | "tv monitor" => "tv",
        "sofa" => "couch",
        "diningtable" => "dining table",
        "pottedplant" => "potted plant",
        "pedestrian" | "people" => "person",
        "bike" => "bicycle",
        _ => return l,
    }
    .to_string()
}

/// A box `[x_min, y_min, x_max, y_max]` in original-image pixels.
pub type BBox = [f32; 4];

pub fn area(b: &BBox) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

pub fn iou(a: &BBox, b: &BBox) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = area(a) + area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// Intersection over the area of `det` (pycocotools' overlap with a crowd region): 1.0 for a
/// detection entirely inside `region`, whatever the region's size.
pub fn ioa(det: &BBox, region: &BBox) -> f32 {
    let iw = (det[2].min(region[2]) - det[0].max(region[0])).max(0.0);
    let ih = (det[3].min(region[3]) - det[1].max(region[1])).max(0.0);
    let a = area(det);
    if a <= 0.0 { 0.0 } else { iw * ih / a }
}

/// A ground-truth object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GtBox {
    pub label: String,
    pub bbox: BBox,
    /// Region that is neither required nor penalized (crowd, "other").
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore: bool,
    /// A COCO crowd region (`iscrowd`, with `ignore`): a detection falls inside it by
    /// intersection over the detection's own area ([`ioa`]), pycocotools' crowd rule; other
    /// ignore regions (pseudo ground truth, "other" classes) use IoU.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub crowd: bool,
}

/// A prediction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PredBox {
    pub label: String,
    pub confidence: f32,
    pub bbox: BBox,
    /// The thresholds at which the pipeline returns this box when that is not "confidence >=
    /// threshold" (a run with serving rules, [`super::served`]); None for every plain run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Window>,
}

impl PredBox {
    /// Whether the pipeline returns this box at confidence threshold `t`: inside its
    /// [`Window`] when it has one, else `confidence >= t`.
    pub fn at(&self, t: f32) -> bool {
        match self.window {
            Some(w) => w.holds(t),
            None => self.confidence >= t,
        }
    }

    /// `(after, until)` of [`Self::at`]: returned at `t` exactly when `after < t <= until`.
    pub fn span(&self) -> (f32, f32) {
        match self.window {
            Some(w) => (w.after, w.until),
            None => (f32::NEG_INFINITY, self.confidence),
        }
    }
}

/// The confidence thresholds `t` with `after < t <= until` (serialized `[after, until]`): where
/// a box of a run with serving rules is returned (B2). With overlap rules a box suppressed by a
/// less confident one comes back once the threshold drops that one (`after` = its score); on a
/// frame whose threshold does not follow the swept one (a night threshold, a night model) a
/// box is returned at every threshold ([`Window::ALWAYS`]) or never (not stored).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "[f32; 2]", into = "[f32; 2]")]
pub struct Window {
    pub after: f32,
    pub until: f32,
}

impl Window {
    /// Every threshold (they lie in (0, 1]).
    pub const ALWAYS: Window = Window {
        after: -1.0,
        until: 2.0,
    };

    pub fn holds(&self, t: f32) -> bool {
        self.after < t && t <= self.until
    }
}

impl From<[f32; 2]> for Window {
    fn from(v: [f32; 2]) -> Self {
        Self {
            after: v[0],
            until: v[1],
        }
    }
}

impl From<Window> for [f32; 2] {
    fn from(w: Window) -> Self {
        [w.after, w.until]
    }
}

/// COCO size bucket of a box.
pub fn size_bucket(b: &BBox) -> &'static str {
    let a = area(b);
    if a < SMALL_AREA {
        "small"
    } else if a < MEDIUM_AREA {
        "medium"
    } else {
        "large"
    }
}

/// How a model's labels relate to the scored ground-truth classes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassMap {
    /// Scored classes in the model's label space ("person", "vehicle", ...).
    pub classes: Vec<String>,
    /// Canonical ground-truth label -> scored class.
    gt: HashMap<String, String>,
    /// Canonical model label -> scored class.
    pred: HashMap<String, String>,
    /// The model has an `animal` group class: [`WILDLIFE`] ground truth is scored as `animal`.
    animal_group: bool,
}

impl ClassMap {
    /// The scored classes of a model with these labels (see the module docs).
    pub fn for_model(model_labels: &[String]) -> Self {
        let labels: Vec<String> = model_labels.iter().map(|l| canonical_label(l)).collect();
        let has = |c: &str| labels.iter().any(|l| l == c);
        let mut m = Self::default();
        for c in CCTV_CLASSES {
            if has(c) {
                m.classes.push(c.to_string());
                m.gt.insert(c.to_string(), c.to_string());
                m.pred.insert(c.to_string(), c.to_string());
            }
        }
        for l in &labels {
            if m.pred.contains_key(l) {
                continue;
            }
            if let Some(class) = species_class(l) {
                if !m.classes.iter().any(|c| c == class) {
                    m.classes.push(class.to_string());
                    m.gt.insert(class.to_string(), class.to_string());
                }
                m.pred.insert(l.clone(), class.to_string());
            }
        }
        for (group, members) in CLASS_GROUPS {
            if has(group) {
                m.classes.push(group.to_string());
                m.pred.insert(group.to_string(), group.to_string());
                for member in members {
                    m.gt.entry(member.to_string())
                        .or_insert_with(|| group.to_string());
                }
                m.animal_group |= group == "animal";
            }
        }
        m
    }

    /// Every label of the model (canonical), plus the [`CLASS_GROUPS`] it has: for AP over all
    /// classes, not just the CCTV ones.
    pub fn all_classes(model_labels: &[String]) -> Self {
        let mut m = Self::for_model(model_labels);
        for l in model_labels {
            let c = canonical_label(l);
            if c.is_empty() || c == "unknown" || m.pred.contains_key(&c) {
                continue;
            }
            m.classes.push(c.clone());
            m.gt.entry(c.clone()).or_insert_with(|| c.clone());
            m.pred.insert(c.clone(), c);
        }
        m
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The scored classes of ground-truth labels `labels` (a set's `scored_labels`).
    pub fn restrict(&self, labels: &[String]) -> Vec<String> {
        let mut v: Vec<String> = labels
            .iter()
            .filter_map(|l| self.gt_class(l).map(str::to_string))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Scored class of a ground-truth label (None = not scored). With an `animal` group class,
    /// a [`WILDLIFE`] label the model has no exact class for is `animal`.
    pub fn gt_class(&self, label: &str) -> Option<&str> {
        let l = canonical_label(label);
        match self.gt.get(&l) {
            Some(c) => Some(c.as_str()),
            None if self.animal_group && is_wildlife(&l) => Some("animal"),
            None => None,
        }
    }

    /// The scored class a user-typed class names (a goal's or a search's `classes`): a scored
    /// class by its canonical name, else the class its ground-truth label is scored as
    /// ("pedestrian" -> person, "car" -> vehicle on a model with a `vehicle` class). None = not
    /// scored; each caller decides whether that is an error.
    pub fn scored_class(&self, label: &str) -> Option<&String> {
        let canon = canonical_label(label);
        self.classes.iter().find(|k| **k == canon).or_else(|| {
            self.gt_class(&canon)
                .and_then(|g| self.classes.iter().find(|k| *k == g))
        })
    }

    /// Scored class of a model label (None = not scored).
    pub fn pred_class(&self, label: &str) -> Option<&str> {
        self.pred.get(&canonical_label(label)).map(String::as_str)
    }

    /// The scored classes an unscored wildlife ground-truth box (`label`, see [`WILDLIFE`])
    /// is an ignore region for: the model's [`ANIMAL_CLASSES`]. Empty when the model scores
    /// `label` itself (a model with a `raccoon` class is scored on raccoons) or it is not a
    /// wildlife label.
    pub fn wildlife_ignore(&self, label: &str) -> Vec<&str> {
        if self.gt_class(label).is_some() || !is_wildlife(label) {
            return Vec::new();
        }
        ANIMAL_CLASSES
            .iter()
            .filter_map(|a| {
                self.classes
                    .iter()
                    .find(|c| c.as_str() == *a)
                    .map(String::as_str)
            })
            .collect()
    }

    /// Ground truth in the scored label space (unscored boxes dropped): the tests' view of
    /// [`Self::gt_class`].
    #[cfg(test)]
    pub fn map_gt(&self, gt: &[GtBox]) -> Vec<GtBox> {
        gt.iter()
            .filter_map(|g| {
                self.gt_class(&g.label).map(|c| GtBox {
                    label: c.to_string(),
                    ..g.clone()
                })
            })
            .collect()
    }

    /// Predictions in the scored label space (unscored ones dropped).
    pub fn map_preds(&self, preds: &[PredBox]) -> Vec<PredBox> {
        preds
            .iter()
            .filter_map(|p| {
                self.pred_class(&p.label).map(|c| PredBox {
                    label: c.to_string(),
                    ..p.clone()
                })
            })
            .collect()
    }
}

/// Outcome of matching one image's predictions against its ground truth.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ImageMatch {
    /// Per prediction (input order): Some(true) TP, Some(false) FP, None ignored.
    pub pred: Vec<Option<bool>>,
    /// Per ground-truth box (input order): matched. Ignored boxes are always false.
    pub gt_matched: Vec<bool>,
    /// Per prediction (input order): index of the ground-truth box it matched (true positives).
    pub pred_gt: Vec<Option<usize>>,
}

/// Greedy COCO matching of `preds` (any order; matched by descending confidence) against `gt`,
/// same class, IoU >= `iou_thr`. Labels must already be in one label space.
#[allow(
    clippy::indexing_slicing,
    reason = "i < preds.len() (from 0..preds.len()) and j < gt.len() (from enumerate); \
     `out.pred`/`out.pred_gt` have preds.len() entries, `out.gt_matched` gt.len()"
)]
pub fn match_image(preds: &[PredBox], gt: &[GtBox], iou_thr: f32) -> ImageMatch {
    let mut order: Vec<usize> = (0..preds.len()).collect();
    order.sort_by(|&a, &b| preds[b].confidence.total_cmp(&preds[a].confidence));
    let mut out = ImageMatch {
        pred: vec![Some(false); preds.len()],
        gt_matched: vec![false; gt.len()],
        pred_gt: vec![None; preds.len()],
    };
    for i in order {
        let p = &preds[i];
        let mut best: Option<(usize, f32)> = None;
        // Unmatched, non-ignored boxes first; an ignored region only if nothing else matches.
        for (j, g) in gt.iter().enumerate() {
            if g.ignore || out.gt_matched[j] || g.label != p.label {
                continue;
            }
            let v = iou(&p.bbox, &g.bbox);
            if v >= iou_thr && best.is_none_or(|(_, b)| v > b) {
                best = Some((j, v));
            }
        }
        match best {
            Some((j, _)) => {
                out.gt_matched[j] = true;
                out.pred[i] = Some(true);
                out.pred_gt[i] = Some(j);
            }
            None => {
                // Crowd regions by intersection over the detection (pycocotools), other
                // ignore regions by IoU.
                let in_ignored = gt.iter().any(|g| {
                    g.ignore && g.label == p.label && {
                        let v = if g.crowd {
                            ioa(&p.bbox, &g.bbox)
                        } else {
                            iou(&p.bbox, &g.bbox)
                        };
                        v >= iou_thr
                    }
                });
                if in_ignored {
                    out.pred[i] = None;
                }
            }
        }
    }
    out
}

/// AP of one class: 101-point interpolated precision. `scored` holds (confidence, is TP) of
/// every non-ignored detection of the class over all images; `npos` the non-ignored ground
/// truth. None when `npos` is 0.
pub fn average_precision(scored: &mut [(f32, bool)], npos: usize) -> Option<f64> {
    if npos == 0 {
        return None;
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut recall = Vec::with_capacity(scored.len());
    let mut precision = Vec::with_capacity(scored.len());
    for &(_, is_tp) in scored.iter() {
        if is_tp {
            tp += 1;
        } else {
            fp += 1;
        }
        recall.push(tp as f64 / npos as f64);
        precision.push(tp as f64 / (tp + fp) as f64);
    }
    // Monotone envelope from the right.
    let mut right_max = f64::NEG_INFINITY;
    for p in precision.iter_mut().rev() {
        if right_max > *p {
            *p = right_max;
        } else {
            right_max = *p;
        }
    }
    let mut sum = 0.0;
    for k in 0..=100 {
        let r = k as f64 / 100.0;
        // First index with recall >= r (recall is non-decreasing).
        let idx = recall.partition_point(|&x| x < r - 1e-12);
        if let Some(p) = precision.get(idx) {
            sum += p;
        }
    }
    Some(sum / 101.0)
}

/// One image's inputs to [`evaluate`], already in the scored label space.
#[derive(Debug, Clone, Default)]
pub struct EvalImage {
    pub gt: Vec<GtBox>,
    /// Predictions at the low evaluation threshold.
    pub preds: Vec<PredBox>,
    /// The scored classes the image's dataset annotates (its `scored_labels`, see
    /// `benchmark::eval_input`); None = every class. A class it does not annotate is out of the
    /// image's alert counts ([`AlertStats`]): nothing can be a false alert or a frame without it.
    pub annotated: Option<Vec<String>>,
}

impl EvalImage {
    /// The image's dataset annotates `class` ([`EvalImage::annotated`]).
    pub fn annotates(&self, class: &str) -> bool {
        self.annotated
            .as_ref()
            .is_none_or(|a| a.iter().any(|c| c == class))
    }
}

/// AP and counts of one class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassMetrics {
    pub class: String,
    /// Non-ignored ground-truth objects.
    pub gt: usize,
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
}

/// Recall of one class at the confidence threshold, IoU 0.5, with its integer counts (a tag's
/// [`super::Breakdown::per_class`], a training run's recall cells): `gt` non-ignored
/// ground-truth objects, `missed` of them unmatched. Integers, so cells add up exactly in any
/// order. The recall itself is derived ([`ClassRecall::recall`]) and never written: a
/// `"recall"` key in older JSON is ignored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassRecall {
    pub class: String,
    pub gt: usize,
    pub missed: usize,
}

impl ClassRecall {
    /// The cell of `class` with `gt` objects, `missed` of them unmatched (clamped to `gt`).
    pub fn new(class: &str, gt: usize, missed: usize) -> Self {
        Self {
            class: class.to_string(),
            gt,
            missed: missed.min(gt),
        }
    }

    /// `(gt - missed) / gt`; None without ground truth.
    pub fn recall(&self) -> Option<f64> {
        (self.gt > 0).then(|| self.gt.saturating_sub(self.missed) as f64 / self.gt as f64)
    }
}

/// Recall per class of `classes` (in their order) over `images` at `threshold`, IoU 0.5, counted
/// exactly as [`evaluate`] counts its per-class recall (every prediction at or above the
/// threshold, greedy matching, an ignore region never a miss); classes without ground truth are
/// left out. Cheaper than [`evaluate`]: no AP.
pub fn class_recall(images: &[EvalImage], classes: &[String], threshold: f32) -> Vec<ClassRecall> {
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    for img in images {
        let (_, _, m) = image_counts(img, threshold);
        // `gt_matched` has one entry per ground-truth box.
        for (g, &hit) in img.gt.iter().zip(&m.gt_matched) {
            if g.ignore {
                continue;
            }
            let e = counts.entry(g.label.as_str()).or_default();
            e.0 += 1;
            e.1 += usize::from(!hit);
        }
    }
    classes
        .iter()
        .filter_map(|c| {
            let &(gt, missed) = counts.get(c.as_str())?;
            (gt > 0).then(|| ClassRecall::new(c, gt, missed))
        })
        .collect()
}

/// Recall at the confidence threshold for one object-size bucket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SizeRecall {
    pub bucket: String,
    pub gt: usize,
    pub recall: Option<f64>,
}

/// Counts and rates at the confidence threshold, IoU 0.5.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Counts {
    pub tp: usize,
    pub fp: usize,
    #[serde(rename = "fn")]
    pub fn_: usize,
}

impl Counts {
    pub fn add(&mut self, o: Counts) {
        self.tp += o.tp;
        self.fp += o.fp;
        self.fn_ += o.fn_;
    }

    /// None without detections.
    pub fn precision(&self) -> Option<f64> {
        let d = self.tp + self.fp;
        (d > 0).then(|| self.tp as f64 / d as f64)
    }

    /// None without ground truth.
    pub fn recall(&self) -> Option<f64> {
        let g = self.tp + self.fn_;
        (g > 0).then(|| self.tp as f64 / g as f64)
    }

    /// [`Counts::f_beta`] with beta 1, the harmonic mean of precision and recall: None without
    /// ground truth, 0 when no object is found (also without any detection).
    pub fn f1(&self) -> Option<f64> {
        self.f_beta(1.0)
    }
}

/// Summary metrics over a set of images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Summary {
    pub images: usize,
    pub counts: Counts,
    pub precision: Option<f64>,
    pub recall: Option<f64>,
    pub f1: Option<f64>,
    /// Mean over the [`supported`] classes ([`Summary::ap_basis`]): those with at least
    /// [`MIN_CLASS_GT`] ground-truth boxes, else every class with ground truth. Results of older
    /// versions (no `ap_basis`) hold the mean over every class with ground truth; they are never
    /// recomputed on load.
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub per_class: Vec<ClassMetrics>,
    pub by_size: Vec<SizeRecall>,
    /// Alerting view at the threshold, see [`AlertStats`]. Results of older versions have
    /// none of these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_recall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle_recall: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frames: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frame_alerts: Option<usize>,
    /// The classes `ap50` / `ap50_95` average (None: results of older versions, or no ground
    /// truth at all).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap_basis: Option<ApBasis>,
    /// AP50 / AP50-95 averaged over every class with ground truth (the headline before
    /// [`MIN_CLASS_GT`]); None in results of older versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap50_all: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap50_95_all: Option<f64>,
    /// Per scored class, false alerts on the frames without it ([`AlertStats::class_alerts`]),
    /// `person` first. Empty in results of older versions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub class_alerts: Vec<ClassAlerts>,
}

/// False alerts of one class at the threshold: frames that have no object of the class but a
/// detection of it (unmatched, not in an ignore region). A camera with parked cars has no empty
/// frame, but plenty of frames without a person: this is where its false person alerts show.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassAlerts {
    pub class: String,
    /// Frames with no ground-truth box of the class (a frame whose only boxes of it are ignore
    /// regions is left out: whether its detection is an alert cannot be judged).
    pub frames_without: usize,
    /// Of `frames_without`, those with a detection of the class at or above the threshold.
    pub alerts: usize,
}

impl ClassAlerts {
    /// `alerts / frames_without` (None without such frames).
    pub fn rate(&self) -> Option<f64> {
        (self.frames_without > 0).then(|| self.alerts as f64 / self.frames_without as f64)
    }
}

impl Summary {
    /// The false alerts of `class` ([`Summary::class_alerts`]).
    pub fn class_alert(&self, class: &str) -> Option<&ClassAlerts> {
        self.class_alerts.iter().find(|c| c.class == class)
    }
}

/// The labels (scored label space) that count as a vehicle for [`AlertStats::vehicle_recall`]:
/// the `vehicle` group class and its members ([`CLASS_GROUPS`]: car, truck, bus).
pub fn is_vehicle_label(label: &str) -> bool {
    CLASS_GROUPS
        .iter()
        .find(|(g, _)| *g == "vehicle")
        .is_some_and(|(g, members)| label == *g || members.contains(&label))
}

/// What CCTV alerting needs at the configured threshold (IoU 0.5, the matching of the counts):
///
/// - `person_recall`: recall of class `person` (the per-class recall; None without person
///   ground truth or when the model has no `person` class).
/// - `vehicle_recall`: recall over vehicle objects, classes merged ([`is_vehicle_label`]): every
///   non-ignored ground-truth box of `vehicle`/`car`/`truck`/`bus` and every detection of those
///   classes are relabelled `vehicle` and matched once more ([`match_image`], greedy by
///   confidence, one detection per object). A car taken by a `truck` detection is a hit here
///   (a miss plus a false positive in the per-class counts), the same as a model with an
///   IPcam-style `vehicle` class is scored. None without vehicle ground truth.
/// - `empty_frames`: images with no non-ignored ground truth of any scored class their dataset
///   annotates ([`EvalImage::annotated`]; ignore regions alone still make a frame empty). An
///   image whose dataset annotates none of the scored classes is no empty frame.
/// - `empty_frame_alerts`: empty frames with at least one detection of a scored, annotated
///   class at or above the threshold that is not inside an ignore region (a false positive by
///   the matching; a detection on a crowd / "other" region is not counted, like everywhere
///   else). On an empty frame nothing can be matched, so whether a detection falls in an
///   ignore region does not depend on the threshold: the frame alerts at `t` exactly when its
///   most confident such detection is at or above `t` (the sweep's
///   [`SweepImage::alert_sample`] relies on it).
/// - `class_alerts`: per scored class `c` ([`ClassAlerts`], `person` first, then `classes`
///   order): frames whose dataset annotates `c` and that have no ground-truth box of `c` at all
///   (a frame whose only `c` boxes are ignore regions is left out), and of those, the frames
///   with a `c` detection at or above the threshold that the matching calls a false positive.
///   Unlike `empty_frame_alerts`, a frame with a parked car still counts as a frame without a
///   person; a frame of a vehicle-only set (no person labels) never does (B1).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AlertStats {
    pub person_recall: Option<f64>,
    pub vehicle_recall: Option<f64>,
    pub empty_frames: usize,
    pub empty_frame_alerts: usize,
    pub class_alerts: Vec<ClassAlerts>,
}

impl AlertStats {
    /// Over `images` for the scored `classes` at `threshold`.
    pub fn of(images: &[EvalImage], classes: &[String], threshold: f32) -> Self {
        let scored = |l: &str| classes.iter().any(|c| c == l);
        let mut person = Counts::default();
        let mut vehicle = Counts::default();
        let mut empty = 0;
        let mut alerts = 0;
        // Person first, then the scored classes in their order.
        let mut order: Vec<&String> = classes.iter().filter(|c| *c == "person").collect();
        order.extend(classes.iter().filter(|c| *c != "person"));
        let mut class_alerts: Vec<ClassAlerts> = order
            .iter()
            .map(|c| ClassAlerts {
                class: (*c).clone(),
                frames_without: 0,
                alerts: 0,
            })
            .collect();
        for img in images {
            // Only the scored classes the image's dataset annotates count on it (B1).
            let counted = |l: &str| scored(l) && img.annotates(l);
            let kept: Vec<PredBox> = img
                .preds
                .iter()
                .filter(|p| p.at(threshold) && counted(&p.label))
                .cloned()
                .collect();
            let gt: Vec<GtBox> = img
                .gt
                .iter()
                .filter(|g| counted(&g.label))
                .cloned()
                .collect();
            let m = match_image(&kept, &gt, 0.5);
            for (g, &hit) in gt.iter().zip(&m.gt_matched) {
                if !g.ignore && g.label == "person" {
                    person.tp += usize::from(hit);
                    person.fn_ += usize::from(!hit);
                }
            }
            if classes.iter().any(|c| img.annotates(c)) && gt.iter().all(|g| g.ignore) {
                empty += 1;
                alerts += usize::from(m.pred.contains(&Some(false)));
            }
            for ca in &mut class_alerts {
                // A class the dataset does not label, or any box of the class (an object, or
                // an ignore region that cannot be judged), takes the frame out.
                if !img.annotates(&ca.class) || gt.iter().any(|g| g.label == ca.class) {
                    continue;
                }
                ca.frames_without += 1;
                let alerted = kept
                    .iter()
                    .zip(&m.pred)
                    .any(|(p, r)| p.label == ca.class && *r == Some(false));
                ca.alerts += usize::from(alerted);
            }
            // Vehicles, classes merged.
            let as_vehicle = |label: &str| is_vehicle_label(label).then(|| "vehicle".to_string());
            let vg: Vec<GtBox> = gt
                .iter()
                .filter_map(|g| as_vehicle(&g.label).map(|label| GtBox { label, ..g.clone() }))
                .collect();
            if vg.iter().any(|g| !g.ignore) {
                let vp: Vec<PredBox> = kept
                    .iter()
                    .filter_map(|p| {
                        as_vehicle(&p.label).map(|label| PredBox { label, ..p.clone() })
                    })
                    .collect();
                let vm = match_image(&vp, &vg, 0.5);
                for (g, &hit) in vg.iter().zip(&vm.gt_matched) {
                    if !g.ignore {
                        vehicle.tp += usize::from(hit);
                        vehicle.fn_ += usize::from(!hit);
                    }
                }
            }
        }
        Self {
            person_recall: person.recall(),
            vehicle_recall: vehicle.recall(),
            empty_frames: empty,
            empty_frame_alerts: alerts,
            class_alerts,
        }
    }
}

/// Counts of one image at `threshold` (IoU 0.5), and its match (for drawing).
pub fn image_counts(img: &EvalImage, threshold: f32) -> (Counts, Vec<PredBox>, ImageMatch) {
    let kept: Vec<PredBox> = img
        .preds
        .iter()
        .filter(|p| p.at(threshold))
        .cloned()
        .collect();
    let m = match_image(&kept, &img.gt, 0.5);
    let tp = m.pred.iter().filter(|x| **x == Some(true)).count();
    let fp = m.pred.iter().filter(|x| **x == Some(false)).count();
    let npos = img.gt.iter().filter(|g| !g.ignore).count();
    (
        Counts {
            tp,
            fp,
            fn_: npos - tp,
        },
        kept,
        m,
    )
}

/// The distinct detections of `preds` for the threshold-free metrics (AP; every caller of AP
/// goes through [`cap`]): an As served box returned on two separate threshold stretches is
/// stored once per stretch ([`super::served::windows`]) and is one detection, not two (the copy
/// would count as an unmatched false positive). Copies are equal in label, box and confidence
/// and differ only in their [`PredBox::window`]; the first is kept. Plain runs have none.
fn distinct(preds: &[PredBox]) -> Vec<&PredBox> {
    let mut out: Vec<&PredBox> = Vec::with_capacity(preds.len());
    for p in preds {
        let copy = p.window.is_some()
            && out.iter().any(|q| {
                q.window.is_some()
                    && q.label == p.label
                    && q.confidence.to_bits() == p.confidence.to_bits()
                    && q.bbox.map(f32::to_bits) == p.bbox.map(f32::to_bits)
            });
        if !copy {
            out.push(p);
        }
    }
    out
}

/// Keep the `MAX_DETS` most confident distinct predictions ([`distinct`]) per class.
pub(crate) fn cap(preds: &[PredBox]) -> Vec<PredBox> {
    let mut by: BTreeMap<&str, Vec<&PredBox>> = BTreeMap::new();
    for p in distinct(preds) {
        by.entry(p.label.as_str()).or_default().push(p);
    }
    let mut out = Vec::new();
    for (_, mut v) in by {
        v.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        out.extend(v.into_iter().take(MAX_DETS).cloned());
    }
    out
}

/// Metrics over `images` for `classes`, with P/R/F1 at `threshold`.
pub fn evaluate(images: &[EvalImage], classes: &[String], threshold: f32) -> Summary {
    let capped: Vec<Vec<PredBox>> = images.iter().map(|i| cap(&i.preds)).collect();
    let mut per_class = Vec::new();
    // Per-class counts at the threshold.
    let mut class_counts: HashMap<&str, Counts> = HashMap::new();
    let mut counts = Counts::default();
    let mut size: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    for img in images {
        let (c, kept, m) = image_counts(img, threshold);
        counts.add(c);
        // `gt_matched` has one entry per ground-truth box.
        for (g, &hit) in img.gt.iter().zip(&m.gt_matched) {
            if g.ignore {
                continue;
            }
            let e = size.entry(size_bucket(&g.bbox)).or_default();
            e.0 += 1;
            e.1 += usize::from(hit);
            let cc = class_counts.entry(g.label.as_str()).or_default();
            if hit {
                cc.tp += 1;
            } else {
                cc.fn_ += 1;
            }
        }
        for (p, r) in kept.iter().zip(&m.pred) {
            if *r == Some(false)
                && let Some(c) = classes.iter().find(|c| **c == p.label)
            {
                class_counts.entry(c.as_str()).or_default().fp += 1;
            }
        }
    }
    for class in classes {
        let npos: usize = images
            .iter()
            .map(|i| {
                i.gt.iter()
                    .filter(|g| !g.ignore && g.label == *class)
                    .count()
            })
            .sum();
        let mut aps = Vec::new();
        for &t in &IOU_THRESHOLDS {
            let mut scored = Vec::new();
            for (img, preds) in images.iter().zip(&capped) {
                let preds: Vec<PredBox> = preds
                    .iter()
                    .filter(|p| p.label == *class)
                    .cloned()
                    .collect();
                let gt: Vec<GtBox> = img
                    .gt
                    .iter()
                    .filter(|g| g.label == *class)
                    .cloned()
                    .collect();
                let m = match_image(&preds, &gt, t);
                for (p, r) in preds.iter().zip(m.pred) {
                    if let Some(tp) = r {
                        scored.push((p.confidence, tp));
                    }
                }
            }
            aps.push(average_precision(&mut scored, npos));
        }
        let ap50 = aps.first().copied().flatten();
        let ap50_95 = ap50.map(|_| aps.iter().flatten().sum::<f64>() / IOU_THRESHOLDS.len() as f64);
        let cc = class_counts
            .get(class.as_str())
            .copied()
            .unwrap_or_default();
        per_class.push(ClassMetrics {
            class: class.clone(),
            gt: npos,
            ap50,
            ap50_95,
            precision: cc.precision(),
            recall: cc.recall(),
        });
    }
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    // Every class with ground truth (the old headline), then the supported ones.
    let with_gt: Vec<&ClassMetrics> = per_class.iter().filter(|c| c.ap50.is_some()).collect();
    let ap50s: Vec<f64> = with_gt.iter().filter_map(|c| c.ap50).collect();
    let ap_all: Vec<f64> = with_gt.iter().filter_map(|c| c.ap50_95).collect();
    let names: Vec<&str> = with_gt.iter().map(|c| c.class.as_str()).collect();
    let gts: Vec<usize> = with_gt.iter().map(|c| c.gt).collect();
    let (basis, idx) = ApBasis::of(&names, &gts);
    let pick = |f: fn(&ClassMetrics) -> Option<f64>| -> Vec<f64> {
        idx.iter()
            .filter_map(|&i| with_gt.get(i).and_then(|c| f(c)))
            .collect()
    };
    let (ap50, ap50_95) = (pick(|c| c.ap50), pick(|c| c.ap50_95));
    let alert = AlertStats::of(images, classes, threshold);
    Summary {
        person_recall: alert.person_recall,
        vehicle_recall: alert.vehicle_recall,
        empty_frames: Some(alert.empty_frames),
        empty_frame_alerts: Some(alert.empty_frame_alerts),
        class_alerts: alert.class_alerts,
        images: images.len(),
        counts,
        precision: counts.precision(),
        recall: counts.recall(),
        f1: counts.f1(),
        ap50: mean(&ap50),
        ap50_95: mean(&ap50_95),
        ap50_all: mean(&ap50s),
        ap50_95_all: mean(&ap_all),
        ap_basis: (!idx.is_empty()).then_some(basis),
        per_class,
        by_size: ["small", "medium", "large"]
            .iter()
            .filter_map(|b| {
                size.get(b).map(|&(gt, hit)| SizeRecall {
                    bucket: b.to_string(),
                    gt,
                    recall: (gt > 0).then(|| hit as f64 / gt as f64),
                })
            })
            .collect(),
    }
}

/// Confidence thresholds of the threshold sweep: 0.05 to 0.95 by 0.05.
pub const SWEEP_THRESHOLDS: [f32; 19] = [
    0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
    0.9, 0.95,
];

impl Counts {
    /// F-beta from the counts, `(1 + b^2) TP / ((1 + b^2) TP + b^2 FN + FP)` (beta 1 = F1,
    /// beta 2 weighs recall four times as much as precision, beta 0.5 precision four times as
    /// much as recall). One rule for every F (B11): None without ground truth (recall is
    /// undefined), 0 when there are objects and none is found, with or without detections
    /// (precision alone is undefined without detections).
    pub fn f_beta(&self, beta: f64) -> Option<f64> {
        if self.tp + self.fn_ == 0 {
            return None;
        }
        let b2 = beta * beta;
        let tp = (1.0 + b2) * self.tp as f64;
        Some(tp / (tp + b2 * self.fn_ as f64 + self.fp as f64))
    }
}

/// Counts and rates at one confidence threshold (IoU 0.5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThresholdPoint {
    pub threshold: f32,
    #[serde(flatten)]
    pub counts: Counts,
    /// None without detections.
    pub precision: Option<f64>,
    /// None without ground truth.
    pub recall: Option<f64>,
    /// [`Counts::f_beta`] with beta 1 and 2.
    pub f1: Option<f64>,
    pub f2: Option<f64>,
    /// False positives per image (0 without images).
    pub fp_per_image: f64,
    /// Frame-level alert rates at this threshold over the pooled (frame, class) samples of the
    /// frame ROC ([`super::roc`], what its curve is drawn from); None when the curve has no
    /// frame samples (small-object scope, results of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<FrameRates>,
    /// Frame-level alert rates over one sample per frame ([`SweepImage::alert_sample`]): what
    /// the `youden` and `fpr:<x>` objectives and the TPR / FPR shown beside their picks use.
    /// None like `frame` (and in results of older versions, which have `frame` only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_frame: Option<FrameRates>,
    /// False alerts on the empty frames at this threshold (the `recall_at_fa:<N>` objective;
    /// defined as [`AlertStats::empty_frame_alerts`]). None without empty frames (or frame
    /// samples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub false_alerts: Option<FalseAlerts>,
}

impl ThresholdPoint {
    pub fn new(threshold: f32, counts: Counts, images: usize) -> Self {
        Self {
            threshold,
            counts,
            precision: counts.precision(),
            recall: counts.recall(),
            f1: counts.f_beta(1.0),
            f2: counts.f_beta(2.0),
            fp_per_image: if images == 0 {
                0.0
            } else {
                counts.fp as f64 / images as f64
            },
            frame: None,
            per_frame: None,
            false_alerts: None,
        }
    }

    /// With frame-level rates.
    pub fn with_frame(mut self, frame: Option<FrameRates>) -> Self {
        self.frame = frame;
        self
    }

    /// The frame rates of the frame objectives: [`ThresholdPoint::per_frame`], else (results of
    /// older versions) the pooled [`ThresholdPoint::frame`].
    pub fn alert_rates(&self) -> Option<&FrameRates> {
        self.per_frame.as_ref().or(self.frame.as_ref())
    }

    /// Without any frame-level figure (the group curves' 0.05 grids keep `benchmark.json`
    /// small).
    pub fn without_frames(mut self) -> Self {
        self.frame = None;
        self.per_frame = None;
        self.false_alerts = None;
        self
    }
}

/// False alerts on the empty frames at one threshold: frames with no non-ignored object of a
/// scored class their dataset annotates, alerting when one of their detections of such a class
/// outside every ignore region is at or above the threshold ([`AlertStats`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FalseAlerts {
    pub empty_frames: usize,
    /// Of `empty_frames`, those that alert.
    pub alerts: usize,
}

impl FalseAlerts {
    /// False alerts per 100 empty frames (None without empty frames).
    pub fn per_100(&self) -> Option<f64> {
        (self.empty_frames > 0).then(|| 100.0 * self.alerts as f64 / self.empty_frames as f64)
    }
}

/// A scored prediction after matching, for the threshold sweep.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepPred {
    /// Counted at thresholds `t` with `after < t <= confidence`: a plain run's prediction at
    /// every threshold up to its confidence (`after` = -inf); one of a run with serving rules
    /// ([`PredBox::window`]) once per stretch of thresholds over which its outcome stays the
    /// same ([`SweepImage::with_iou`]).
    pub confidence: f32,
    pub after: f32,
    /// Scored class.
    pub class: String,
    pub tp: bool,
    /// Counts in the small-object scope: a true positive of a small object, or a small false
    /// positive.
    pub small: bool,
}

/// One image matched once (at IoU 0.5) for the threshold sweep: its non-ignored ground truth
/// and its scored (non-ignored) predictions.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SweepImage {
    /// Non-ignored ground truth: (class, small).
    pub gt: Vec<(String, bool)>,
    /// Predictions outside every ignore region (a prediction the matching ignores is left
    /// out).
    pub preds: Vec<SweepPred>,
    /// Classes with an ignore region in the image (deduplicated).
    pub ignored: Vec<String>,
    /// Frame samples of the classes annotated in the image ([`super::roc`]); empty unless added
    /// with [`SweepImage::with_frames`].
    pub frames: Vec<FrameSample>,
    /// The scored classes the image's dataset annotates; empty unless added with
    /// [`SweepImage::with_frames`] (then the image gives no [`SweepImage::alert_sample`]).
    pub frame_classes: Vec<String>,
}

/// One frame's alert sample in a scope ([`SweepImage::alert_sample`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AlertSample {
    /// The frame has a non-ignored object of a class in scope.
    pub positive: bool,
    /// Not positive, but it has an ignore region of a class in scope.
    pub ignore_only: bool,
    /// The highest confidence of its detections of a class in scope outside every ignore
    /// region (0 without one).
    pub score: f32,
    /// The thresholds `t` at which the frame alerts, as disjoint `(after, until]` stretches
    /// ascending: `[(-inf, score)]` for a plain run (it alerts exactly when `score >= t`), the
    /// union of its predictions' stretches for a run with serving rules.
    pub spans: Vec<(f32, f32)>,
}

impl SweepImage {
    /// Match `img` (predictions at the low evaluation threshold) once; see the module docs for
    /// why every higher threshold follows exactly.
    pub fn of(img: &EvalImage) -> Self {
        Self::with_iou(img, 0.5)
    }

    /// [`SweepImage::of`] with matches at IoU >= `iou`. An image with windowed predictions (a
    /// run with serving rules) is matched once per stretch of thresholds over which the same
    /// boxes are returned ([`windowed_preds`]): greedy matching of what is returned there.
    pub fn with_iou(img: &EvalImage, iou: f32) -> Self {
        let is_small = |b: &BBox| area(b) < SMALL_AREA;
        let preds = if img.preds.iter().any(|p| p.window.is_some()) {
            windowed_preds(img, iou)
        } else {
            let m = match_image(&img.preds, &img.gt, iou);
            img.preds
                .iter()
                .zip(m.pred.iter().zip(&m.pred_gt))
                .filter_map(|(p, (r, j))| {
                    let tp = (*r)?;
                    let small = match j {
                        Some(j) => img.gt.get(*j).is_some_and(|g| is_small(&g.bbox)),
                        None => is_small(&p.bbox),
                    };
                    Some(SweepPred {
                        confidence: p.confidence,
                        after: f32::NEG_INFINITY,
                        class: p.label.clone(),
                        tp,
                        small,
                    })
                })
                .collect()
        };
        let mut ignored: Vec<String> = img
            .gt
            .iter()
            .filter(|g| g.ignore)
            .map(|g| g.label.clone())
            .collect();
        ignored.sort();
        ignored.dedup();
        Self {
            gt: img
                .gt
                .iter()
                .filter(|g| !g.ignore)
                .map(|g| (g.label.clone(), is_small(&g.bbox)))
                .collect(),
            preds,
            ignored,
            frames: Vec::new(),
            frame_classes: Vec::new(),
        }
    }

    /// With the frame samples of `img` for `classes` (the scored classes its dataset
    /// annotates): the per-class samples of the frame ROC and the classes of
    /// [`SweepImage::alert_sample`].
    pub fn with_frames(mut self, img: &EvalImage, classes: &[String]) -> Self {
        self.frames = frame_samples(img, classes);
        self.frame_classes = classes.to_vec();
        self
    }

    /// The frame as one alert sample over the classes of `scope` its dataset annotates (None:
    /// it annotates none of them, the small-object scope, or no frame classes were added). A
    /// prediction's match does not depend on the threshold (greedy matching, see the module
    /// docs), and neither does a prediction falling in an ignore region; so "the frame alerts
    /// at `t`" is exactly "`score >= t`", for empty frames and frames with objects alike.
    pub fn alert_sample(&self, scope: SweepScope) -> Option<AlertSample> {
        if matches!(scope, SweepScope::Small) {
            return None;
        }
        let in_scope = |c: &str| scope.gt(c, false) && self.frame_classes.iter().any(|f| f == c);
        if !self.frame_classes.iter().any(|c| scope.gt(c, false)) {
            return None;
        }
        let positive = self.gt.iter().any(|(c, _)| in_scope(c));
        let mine = || self.preds.iter().filter(|p| in_scope(&p.class));
        let spans = union_spans(mine().map(|p| (p.after, p.confidence)).collect());
        Some(AlertSample {
            positive,
            ignore_only: !positive && self.ignored.iter().any(|c| in_scope(c)),
            score: mine().map(|p| p.confidence).fold(0.0f32, f32::max),
            spans: if spans.is_empty() {
                vec![(f32::NEG_INFINITY, 0.0)]
            } else {
                spans
            },
        })
    }
}

/// The sweep predictions of an image with windowed predictions ([`PredBox::window`]). The
/// returned boxes change only at their windows' ends, so between two consecutive ends
/// (`(lower, t]`) the same boxes are returned at every threshold: they are matched as a
/// run at `t` would match them ([`match_image`]), and each scored one counts on that stretch
/// (extended over the stretches above while its outcome, TP or FP and small or not, stays the
/// same). Exact at every threshold, not only on a grid.
#[allow(
    clippy::indexing_slicing,
    reason = "every index comes from enumerate() over the slice it indexes; `open` and `next`      have img.preds.len() entries, `out` indices come from its own pushes"
)]
fn windowed_preds(img: &EvalImage, iou: f32) -> Vec<SweepPred> {
    let is_small = |b: &BBox| area(b) < SMALL_AREA;
    let mut keys: Vec<f32> = img
        .preds
        .iter()
        .flat_map(|p| {
            let (a, u) = p.span();
            [a, u]
        })
        .filter(|k| k.is_finite())
        .collect();
    keys.sort_by(f32::total_cmp);
    keys.dedup();
    let n = img.preds.len();
    let mut out: Vec<SweepPred> = Vec::new();
    // Per prediction: its entry on the stretch just below (index into `out`, TP, small).
    let mut open: Vec<Option<(usize, bool, bool)>> = vec![None; n];
    let mut lower = f32::NEG_INFINITY;
    for &t in &keys {
        let idx: Vec<usize> = (0..n).filter(|&i| img.preds[i].at(t)).collect();
        let present: Vec<PredBox> = idx.iter().map(|&i| img.preds[i].clone()).collect();
        let m = match_image(&present, &img.gt, iou);
        let mut next: Vec<Option<(usize, bool, bool)>> = vec![None; n];
        for (k, &i) in idx.iter().enumerate() {
            let Some(tp) = m.pred[k] else {
                continue;
            };
            let small = match m.pred_gt[k] {
                Some(j) => img.gt.get(j).is_some_and(|g| is_small(&g.bbox)),
                None => is_small(&present[k].bbox),
            };
            next[i] = Some(match open[i] {
                Some((e, otp, osmall)) if otp == tp && osmall == small => {
                    out[e].confidence = t;
                    (e, tp, small)
                }
                _ => {
                    out.push(SweepPred {
                        confidence: t,
                        after: lower,
                        class: present[k].label.clone(),
                        tp,
                        small,
                    });
                    (out.len() - 1, tp, small)
                }
            });
        }
        open = next;
        lower = t;
    }
    out
}

/// The union of `(after, until]` stretches as disjoint stretches, ascending (empty ones
/// dropped; touching ones joined).
pub(crate) fn union_spans(mut v: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    v.retain(|(a, u)| a < u);
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f32, f32)> = Vec::new();
    for (a, u) in v {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(u),
            _ => out.push((a, u)),
        }
    }
    out
}

/// Which objects and predictions a curve counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweepScope<'a> {
    /// Every scored class.
    All,
    /// One scored class.
    Class(&'a str),
    /// Small objects (< 32x32 px): recall over small ground truth; a true positive of a larger
    /// object is not counted, and a false positive only when its box is small (COCO's area
    /// range rule).
    Small,
}

impl SweepScope<'_> {
    fn gt(&self, class: &str, small: bool) -> bool {
        match self {
            SweepScope::All => true,
            SweepScope::Class(c) => *c == class,
            SweepScope::Small => small,
        }
    }

    fn pred(&self, p: &SweepPred) -> bool {
        self.gt(&p.class, p.small)
    }

    /// Frame samples in scope: every class, or one; none for small objects (a frame-level
    /// alert has no object size).
    fn frame(&self, f: &FrameSample) -> bool {
        match self {
            SweepScope::All => true,
            SweepScope::Class(c) => *c == f.class,
            SweepScope::Small => false,
        }
    }
}

/// A running count of `+1` / `-1` entries as a count (never below 0: an entry's `-1` sorts
/// below its `+1`).
fn count(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(usize::MAX)
}

/// Counts over `images` at `threshold` (the predictions counted there: confidence >=
/// `threshold`, and above their `after`).
pub fn sweep_counts(images: &[&SweepImage], scope: SweepScope, threshold: f32) -> Counts {
    let mut c = Counts::default();
    for img in images {
        let npos = img.gt.iter().filter(|(l, s)| scope.gt(l, *s)).count();
        let mut tp = 0;
        for p in img
            .preds
            .iter()
            .filter(|p| p.after < threshold && p.confidence >= threshold && scope.pred(p))
        {
            if p.tp {
                tp += 1;
            } else {
                c.fp += 1;
            }
        }
        c.tp += tp;
        c.fn_ += npos - tp;
    }
    c
}

/// The curve over `thresholds` (the tests' check of [`sweep_counts`]).
#[cfg(test)]
pub fn threshold_curve(
    images: &[&SweepImage],
    scope: SweepScope,
    thresholds: &[f32],
) -> Vec<ThresholdPoint> {
    thresholds
        .iter()
        .map(|&t| ThresholdPoint::new(t, sweep_counts(images, scope, t), images.len()))
        .collect()
}

/// Cumulative counts at every distinct prediction confidence of a scope: precision, recall
/// and F only change at those values, so this is the exact curve. Built with one sort and one
/// pass with running TP / FP counts (FN = scored ground truth - TP; predictions in ignore
/// regions are not in [`SweepImage::preds`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Breakpoints {
    /// Scored (non-ignored) ground truth in the scope.
    pub npos: usize,
    pub images: usize,
    /// `(confidence, TP, FP)` with every prediction at or above `confidence`, by descending
    /// confidence (one entry per distinct confidence).
    pub steps: Vec<(f32, usize, usize)>,
    /// Frame-level steps of the scope's frame samples, pooled over classes (None without
    /// samples).
    pub frames: Option<FrameSteps>,
    /// Frame-level steps over one sample per frame ([`SweepImage::alert_sample`]): positive
    /// with an object in scope, negative without (frames whose only boxes in scope are ignore
    /// regions are left out). None without samples.
    pub per_frame: Option<FrameSteps>,
    /// The empty frames' alert scores as negative samples (frames without an object in scope,
    /// ignore-only frames included): [`ThresholdPoint::false_alerts`]. None without samples.
    pub empty: Option<FrameSteps>,
}

impl Breakpoints {
    pub fn new(images: &[&SweepImage], scope: SweepScope) -> Self {
        // (threshold, TP, +1 / -1): a prediction counts from its confidence down to just
        // above its `after` (a plain run's: down to every threshold).
        let mut preds: Vec<(f32, bool, i64)> = Vec::new();
        let mut npos = 0;
        for img in images {
            npos += img.gt.iter().filter(|(l, s)| scope.gt(l, *s)).count();
            for p in img.preds.iter().filter(|p| scope.pred(p)) {
                preds.push((p.confidence, p.tp, 1));
                if p.after.is_finite() {
                    preds.push((p.after, p.tp, -1));
                }
            }
        }
        preds.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut steps: Vec<(f32, usize, usize)> = Vec::new();
        let (mut tp, mut fp) = (0i64, 0i64);
        for (i, &(c, is_tp, w)) in preds.iter().enumerate() {
            if is_tp {
                tp += w;
            } else {
                fp += w;
            }
            // Close the step after the last prediction of this confidence.
            if preds.get(i + 1).is_none_or(|n| n.0 != c) {
                steps.push((c, count(tp), count(fp)));
            }
        }
        let frames = FrameSteps::new(
            images
                .iter()
                .flat_map(|i| i.frames.iter())
                .filter(|f| scope.frame(f)),
        );
        let samples: Vec<AlertSample> = images
            .iter()
            .filter_map(|i| i.alert_sample(scope))
            .collect();
        // Some (with no sample) whenever there are pooled samples, so an old point's pooled
        // rates are never taken for these ([`ThresholdPoint::alert_rates`]).
        let per_frame = FrameSteps::of_spans(
            samples
                .iter()
                .filter(|a| a.positive || !a.ignore_only)
                .map(|a| (a.spans.as_slice(), a.positive))
                .collect(),
        )
        .or_else(|| frames.as_ref().map(|_| FrameSteps::default()));
        let empty = FrameSteps::of_spans(
            samples
                .iter()
                .filter(|a| !a.positive)
                .map(|a| (a.spans.as_slice(), false))
                .collect(),
        );
        Self {
            npos,
            images: images.len(),
            steps,
            frames,
            per_frame,
            empty,
        }
    }

    /// Pooled frame rates at `t` (None without frame samples).
    pub fn frame_at(&self, t: f32) -> Option<FrameRates> {
        self.frames.as_ref().map(|f| f.rates_at(t))
    }

    /// Frame rates at `t` over one sample per frame (None without samples).
    pub fn per_frame_at(&self, t: f32) -> Option<FrameRates> {
        self.per_frame.as_ref().map(|f| f.rates_at(t))
    }

    /// False alerts on the empty frames at `t` (None without frame samples).
    pub fn false_alerts_at(&self, t: f32) -> Option<FalseAlerts> {
        self.empty.as_ref().map(|e| FalseAlerts {
            empty_frames: e.negatives,
            alerts: e.rates_at(t).fp,
        })
    }

    /// Counts with the predictions at or above `t` (binary search over the steps).
    pub fn counts_at(&self, t: f32) -> Counts {
        let n = self.steps.partition_point(|s| s.0 >= t);
        let (tp, fp) = n
            .checked_sub(1)
            .and_then(|i| self.steps.get(i))
            .map_or((0, 0), |s| (s.1, s.2));
        Counts {
            tp,
            fp,
            fn_: self.npos - tp,
        }
    }

    pub fn point_at(&self, t: f32) -> ThresholdPoint {
        ThresholdPoint {
            per_frame: self.per_frame_at(t),
            false_alerts: self.false_alerts_at(t),
            ..ThresholdPoint::new(t, self.counts_at(t), self.images).with_frame(self.frame_at(t))
        }
    }

    /// The exact curve (one point per distinct confidence, ascending threshold) thinned to at
    /// most `max` points, keeping the first and the last (for charts).
    pub fn decimated(&self, max: usize) -> Vec<ThresholdPoint> {
        let pts: Vec<ThresholdPoint> = self
            .steps
            .iter()
            .rev()
            .map(|&(c, tp, fp)| {
                ThresholdPoint::new(
                    c,
                    Counts {
                        tp,
                        fp,
                        fn_: self.npos - tp,
                    },
                    self.images,
                )
            })
            .collect();
        if pts.len() <= max || max < 2 {
            return pts;
        }
        let last = pts.len() - 1;
        // (i * last + (max-1)/2) / (max-1) <= last for i < max, so every index is in bounds.
        (0..max)
            .filter_map(|i| pts.get((i * last + (max - 1) / 2) / (max - 1)).copied())
            .collect()
    }
}

#[cfg(test)]
mod tests;
