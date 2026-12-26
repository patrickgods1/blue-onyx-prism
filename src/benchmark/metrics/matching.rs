//! Boxes and their matching: ground truth and predictions ([`GtBox`], [`PredBox`], the thresholds a
//! box is returned at, [`Window`]), overlap ([`iou`], [`ioa`]), the size buckets, and one image's
//! predictions against its ground truth as pycocotools matches them ([`match_image`]).

use serde::{Deserialize, Serialize};

/// COCO object-size buckets (box area in original-image pixels): small < 32^2 <= medium < 96^2.
pub const SMALL_AREA: f32 = 32.0 * 32.0;
pub const MEDIUM_AREA: f32 = 96.0 * 96.0;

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
    /// threshold" (a run with serving rules, [`super::super::served`]); None for every plain run.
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

/// One image's inputs to [`evaluate`](super::evaluate), already in the scored label space.
#[derive(Debug, Clone, Default)]
pub struct EvalImage {
    pub gt: Vec<GtBox>,
    /// Predictions at the low evaluation threshold.
    pub preds: Vec<PredBox>,
    /// The scored classes the image's dataset annotates (its `scored_labels`, see
    /// `benchmark::eval_input`); None = every class. A class it does not annotate is out of the
    /// image's alert counts ([`AlertStats`](super::AlertStats)): nothing can be a false alert or a
    /// frame without it.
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
