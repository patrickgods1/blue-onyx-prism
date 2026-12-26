//! What `scripts/autolabel.py` returns for a frame ([`FrameProposals`]), the triage of each
//! proposal ([`triage`]) and the pending `source: auto` boxes made of them ([`to_boxes`]).

use super::map_label;
use crate::collect::labels::{self, AutoInfo, BoxState, LabelBox, Source, Triage, VlmCheck};
use crate::resources::catalog::SAM3_KEY;
use crate::training::autolabel::Category;
use crate::training::autolabel::night::MDV6_KEY;
use serde::Deserialize;
use std::collections::BTreeMap;

/// The VLM check of a box, as the script reports it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct VlmOut {
    #[serde(default)]
    pub model: String,
    pub answer: String,
    pub expected: String,
    pub ok: bool,
}

/// One fused box of the script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Proposal {
    pub label: String,
    pub bbox: [f32; 4],
    pub score: f32,
    /// Best score per labeler (`gdino` or `sam3`, `rfdetr`).
    #[serde(default)]
    pub sources: BTreeMap<String, f32>,
    #[serde(default)]
    pub agree: bool,
    #[serde(default)]
    pub vlm: Option<VlmOut>,
    #[serde(default)]
    pub species_scores: BTreeMap<String, f32>,
    /// A MegaDetector `animal` box SigLIP 2 could not name (its top species below 0.5): the label is
    /// that best guess ("animal?" in its reasons, always reviewed).
    #[serde(default)]
    pub animal_guess: bool,
    /// The views of a night frame that found it (`original`, `enhanced`; empty: one view only,
    /// [`super::super::night`]).
    #[serde(default)]
    pub views: Vec<String>,
    /// Its score came from the enhanced copy (it beat the original's for the same object).
    #[serde(default)]
    pub enhanced_raised: bool,
}

/// The reason of a box only the enhanced night copy found ([`Proposal::views`]). Stored in the box's
/// `why`, which a review keeps, so the verdicts on such boxes can be counted later.
pub const ENHANCED_ONLY_WHY: &str = "found on the enhanced night copy only: always reviewed";
/// The reason of a box whose score came from the enhanced night copy ([`Proposal::enhanced_raised`]).
pub const ENHANCED_RAISED_WHY: &str =
    "its score came from the enhanced night copy: always reviewed";

/// Whether a proposal's `views` are the enhanced copy alone.
fn enhanced_only(views: &[String]) -> bool {
    !views.is_empty() && views.iter().all(|v| v == "enhanced")
}

/// Whether a stored box got its place or score from the enhanced copy (its reasons say so): never
/// dismissed for its score, never accepted at a parked spot.
pub fn enhanced_evidence(b: &LabelBox) -> bool {
    b.auto
        .why
        .iter()
        .any(|w| w == ENHANCED_ONLY_WHY || w == ENHANCED_RAISED_WHY)
}

/// What MegaDetector did on one frame (`md_merge`'s counts).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub struct MdCounts {
    #[serde(default)]
    pub votes: usize,
    #[serde(default)]
    pub added: usize,
    #[serde(default)]
    pub dropped: usize,
    #[serde(default)]
    pub guesses: usize,
}

/// One output line of the script.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FrameProposals {
    pub frame: String,
    #[serde(default)]
    pub boxes: Vec<Proposal>,
    /// Whether the labelers also looked at an enhanced copy ([`super::super::night`]); written on
    /// every line by the script since that option, None on a line of an older script.
    #[serde(default)]
    pub enhanced: Option<bool>,
    /// Per labeler, boxes only the enhanced copy found.
    #[serde(default)]
    pub enhanced_boxes: BTreeMap<String, usize>,
    /// MegaDetector ran on this frame.
    #[serde(default)]
    pub mdv6: Option<MdCounts>,
}

/// Whether only MegaDetector found `sources` (a proposal's, a box's `labelers`): such a box never
/// triages `accept`, is never dismissed for its score and never accepted at a parked spot
/// ([`super::super::night`]).
pub fn mdv6_only<V>(sources: &BTreeMap<String, V>) -> bool {
    sources.contains_key(MDV6_KEY) && sources.len() == 1
}

/// The triage of a proposal on a `scene` frame: `accept` only when both labelers agree, the
/// fused score is at least `accept_score`, it is not a person or an animal at night (`night` /
/// `ir`), the VLM did not object, SigLIP ranks the box's own species first, SAM 3 did not find
/// it, MegaDetector is not its only finder and the enhanced night copy neither found it alone nor
/// gave it its score ([`ACCEPT_SCORE`](super::ACCEPT_SCORE) was tuned on MM-Grounding-DINO +
/// RF-DETR on original frames, and a bulk accept reaches the exports); else `review` with the
/// reasons. A MegaDetector vote on a box never moves it toward `accept`: it is not one of the two
/// labelers `agree` is about.
pub fn triage(p: &Proposal, scene: &str, accept_score: f32) -> (Triage, Vec<String>) {
    let mut why = Vec::new();
    if mdv6_only(&p.sources) {
        why.push("found by MegaDetector only: always reviewed".to_string());
    } else if !p.agree {
        let who: Vec<&str> = p
            .sources
            .keys()
            .map(String::as_str)
            .filter(|k| *k != MDV6_KEY)
            .collect();
        why.push(format!(
            "found by {} only",
            if who.is_empty() {
                "one labeler".to_string()
            } else {
                who.join(", ")
            }
        ));
    }
    if p.score < accept_score {
        why.push(format!("score {:.2} below {accept_score:.2}", p.score));
    }
    if p.sources.contains_key(SAM3_KEY) {
        why.push("found by SAM 3: always reviewed".to_string());
    }
    if enhanced_only(&p.views) {
        why.push(ENHANCED_ONLY_WHY.to_string());
    } else if p.enhanced_raised {
        why.push(ENHANCED_RAISED_WHY.to_string());
    }
    if p.animal_guess {
        why.push(match p.species_scores.get(&p.label) {
            Some(s) => format!(
                "animal? MegaDetector found an animal; SigLIP's best guess is {} ({s:.2})",
                p.label
            ),
            None => format!(
                "animal? MegaDetector found an animal; {} is this run's only animal class, \
                 nothing ranked the species",
                p.label
            ),
        });
    }
    if let Some(n) = night_review(&p.label, scene) {
        why.push(n.to_string());
    }
    if let Some(v) = &p.vlm
        && !v.ok
    {
        why.push(vlm_objection(p, v));
    }
    if let Some((top, s)) = siglip_objection(&p.label, &p.species_scores) {
        why.push(format!("SigLIP ranks {top} first ({s:.2})"));
    }
    if why.is_empty() {
        (Triage::Accept, why)
    } else {
        (Triage::Review, why)
    }
}

/// A VLM "no" as a reason. `expected: "yes"` marks the yes/no question; label files of older runs
/// hold the seven-way answer (`plant`, expected `person`), which the Review tab still shows.
fn vlm_objection(p: &Proposal, v: &VlmOut) -> String {
    let who = if v.model.is_empty() {
        "the VLM"
    } else {
        &v.model
    };
    if v.expected == "yes" {
        return format!("{who} sees no {}", p.label);
    }
    let answer = if v.answer.is_empty() {
        "nothing"
    } else {
        &v.answer
    };
    format!("{who} says {answer} (expected {})", v.expected)
}

/// The species SigLIP ranks first when that is not `label`: an objection to the box's class.
pub(super) fn siglip_objection<'a>(
    label: &str,
    scores: &'a BTreeMap<String, f32>,
) -> Option<(&'a String, &'a f32)> {
    scores
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .filter(|(k, _)| !k.eq_ignore_ascii_case(label))
}

/// Why a `label` box on a `scene` frame is always reviewed: a person or an animal at night
/// (`night` / `ir`). The labelers' [`triage`] and a model's [`model_triage`](super::model_triage)
/// share the rule.
pub fn night_review(label: &str, scene: &str) -> Option<&'static str> {
    if !crate::image_stats::Scene::parse(scene).is_some_and(crate::image_stats::Scene::is_night) {
        return None;
    }
    match Category::of(label) {
        Category::Person => Some("a person at night: always reviewed"),
        Category::Animal => Some("an animal at night: always reviewed"),
        _ => None,
    }
}

fn round(v: f32, scale: f32) -> f32 {
    (v * scale).round() / scale
}

/// [`to_boxes`] with what it left out and renamed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Boxes {
    pub boxes: Vec<LabelBox>,
    /// Proposals whose label is no class of the run, also after [`map_label`].
    pub other_class: usize,
    /// Labels given the class list's spelling: model label -> class (`motorbike` ->
    /// `motorcycle`); a case-only change is not listed.
    pub renamed: BTreeMap<String, String>,
}

/// The pending `source: auto` boxes of `proposals` for a `w` x `h` frame of `scene`. Each label
/// is mapped onto `classes` ([`map_label`]; the original kept in `model_label` when it is not
/// just another case): labels outside `classes` and boxes smaller than [`labels::MIN_BOX_PX`]
/// after clamping are left out; coordinates rounded to 0.1 px, scores to 4 decimals.
pub fn to_boxes(
    proposals: &[Proposal],
    classes: &[String],
    scene: &str,
    w: u32,
    h: u32,
    accept_score: f32,
) -> Vec<LabelBox> {
    to_boxes_counted(proposals, classes, scene, w, h, accept_score).boxes
}

/// [`to_boxes`], counting the proposals of other classes and the renamed labels.
pub fn to_boxes_counted(
    proposals: &[Proposal],
    classes: &[String],
    scene: &str,
    w: u32,
    h: u32,
    accept_score: f32,
) -> Boxes {
    let mut out = Boxes::default();
    for p in proposals {
        if !(p.bbox.iter().all(|v| v.is_finite()) && p.score.is_finite()) {
            continue;
        }
        let Some(class) = map_label(&p.label, classes) else {
            out.other_class += 1;
            continue;
        };
        let model_label = (!class.eq_ignore_ascii_case(p.label.trim())).then(|| {
            p.label
                .chars()
                .take(labels::MAX_LABEL_LEN)
                .collect::<String>()
        });
        let mapped;
        let p = if class == p.label {
            p
        } else {
            mapped = Proposal {
                label: class.to_string(),
                ..p.clone()
            };
            &mapped
        };
        if let Some(b) = proposal_box(p, scene, w, h, accept_score) {
            if let Some(m) = &model_label {
                out.renamed.insert(m.clone(), class.to_string());
            }
            out.boxes.push(LabelBox { model_label, ..b });
        }
    }
    out
}

/// The box of one proposal whose label is a class of the run (None: too small).
fn proposal_box(p: &Proposal, scene: &str, w: u32, h: u32, accept_score: f32) -> Option<LabelBox> {
    let b = labels::clamp_box(p.bbox, w, h).map(|v| round(v, 10.0));
    if b[2] - b[0] < labels::MIN_BOX_PX || b[3] - b[1] < labels::MIN_BOX_PX {
        return None;
    }
    let (t, why) = triage(p, scene, accept_score);
    let labelers: BTreeMap<String, f32> = p
        .sources
        .iter()
        .filter(|(_, s)| s.is_finite())
        .map(|(k, s)| (k.clone(), round(s.clamp(0.0, 1.0), 1e4)))
        .collect();
    Some(LabelBox {
        label: p.label.clone(),
        bbox: b,
        source: Source::Auto,
        score: Some(round(p.score.clamp(0.0, 1.0), 1e4)),
        state: BoxState::Pending,
        origin: None,
        reason: Some(format!(
            "auto: {}",
            labelers.keys().cloned().collect::<Vec<_>>().join(" + ")
        )),
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo {
            agree: Some(p.agree),
            triage: Some(t),
            why,
            labelers,
            vlm: p.vlm.as_ref().map(|v| VlmCheck {
                model: v.model.chars().take(labels::MAX_LABEL_LEN).collect(),
                answer: v.answer.chars().take(labels::MAX_LABEL_LEN).collect(),
                expected: v.expected.chars().take(labels::MAX_LABEL_LEN).collect(),
                ok: v.ok,
            }),
            species_scores: p
                .species_scores
                .iter()
                .filter(|(_, s)| s.is_finite())
                .map(|(k, s)| (k.clone(), round(s.clamp(0.0, 1.0), 1e4)))
                .collect(),
            auto_label: None,
            auto_score: None,
            likely: false,
            audit: false,
            spot_rejections: None,
            parked: None,
        },
    })
}
