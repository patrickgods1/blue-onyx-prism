//! Night and IR frames in a labelers run (docs/training/autolabel.md "Night and IR frames"): the two extras
//! `scripts/autolabel.py` applies to frames whose scene is `night` or `ir`, and what the frames'
//! marker says about them.
//!
//! - **The enhanced view** ([`AutolabelRequest::night_enhance`], default [`DEFAULT_NIGHT_ENHANCE`]):
//!   every labeler also runs on a copy enhanced by a [`Preprocess`] mode; the script's
//!   `enhance_array` is the byte-for-byte twin of [`crate::model::enhance::apply`] (the parity test
//!   in `night/tests.rs`).
//!   Its boxes join the original's per labeler (one object of one kind found on both is one
//!   box, the higher score kept), the geometry is the same, so boxes map 1:1; the VLM and SigLIP 2
//!   crop the original, the stored frame. The copy is added, never put in the original's place:
//!   `docs/NIGHT_IR.md` measured CLAHE and gamma on every frame lowering the service models' person
//!   recall by 3 to 13 points on ExDark, so the union keeps every box the original gives and only
//!   adds those the copy gives. Each box records its views; [`super::triage`] never accepts a box
//!   the copy alone found or whose score came from it, nor hides one for its score, and says so in
//!   its reasons (`ENHANCED_ONLY_WHY`, `ENHANCED_RAISED_WHY`), so the verdicts on them can be
//!   counted. A request stored without the option reads as [`DEFAULT_NIGHT_ENHANCE`], as a new one.
//! - **MegaDetector v6** ([`AutolabelRequest::mdv6`], opt-in): `MDV6-yolov9-c.pt` ([`MDV6_MODEL`],
//!   the catalog's export pin, AGPL-3.0, 52 MB) through the training environment's Ultralytics,
//!   at [`MDV6_THRESHOLD`]. Its `animal` boxes are named by SigLIP 2 over the run's animal classes:
//!   the top species from 0.5 names the box; below it the box keeps that guess with `animal_guess`
//!   ("animal?" on the Review tab, with the scores). A box on one of the other labelers' boxes of the
//!   same object is a vote (`labelers["mdv6"]`, [`MDV6_KEY`]), so agreement counts it; any other is
//!   a box of its own. [`super::triage`] never accepts a box only MegaDetector found (its constants
//!   were tuned on MM-Grounding-DINO + RF-DETR, and a bulk accept reaches the exports), never hides
//!   one for its score, and never accepts one at a parked spot.
//!
//! The frames' marker names both on night and IR frames only: a run expects [`frame_labeler`] and
//! writes [`done_labeler`], what the script reports it did on the frame (an enhancement that failed
//! there leaves `night-<mode>` out, so the next run labels the frame again). A marker with more
//! extras than a run asks for covers it ([`marker_covers`]): after a MegaDetector run, a run without
//! it skips the frame.

use super::AutolabelRequest;
use crate::model::enhance::Preprocess;
use crate::resources::catalog::{self as res_catalog, Resource};

/// The enhancement of a new request: CLAHE (clip 2, 8 x 8 tiles), OpenCV's usual setting. It
/// brightens shadows locally without the global gamma's washed-out highlights (IR spotlights).
pub const DEFAULT_NIGHT_ENHANCE: Preprocess = Preprocess::CLAHE;

/// The catalog model whose weights MegaDetector runs from (the export pin's Zenodo file).
pub const MDV6_MODEL: &str = "mdv6-yolov9-c";
/// MegaDetector's key in a box's `labelers` (`scripts/autolabel.py` `MD_KEY`).
pub const MDV6_KEY: &str = "mdv6";
/// MegaDetector's score threshold: the value MegaDetector's own tools suggest for reviewing
/// camera-trap images (0.2); every box is reviewed, so a lower value only adds false ones.
pub const MDV6_THRESHOLD: f32 = 0.2;

/// Whether a frame of `scene` gets the night extras.
pub fn is_night(scene: &str) -> bool {
    crate::image_stats::Scene::parse(scene).is_some_and(crate::image_stats::Scene::is_night)
}

/// MegaDetector's weights pin.
pub fn mdv6_weights() -> Option<&'static Resource> {
    res_catalog::export_model(MDV6_MODEL)
}

/// The enhancement a labelers run of `r` applies (None: off, or a run with a model, which runs in
/// this process without it).
pub fn enhancement(r: &AutolabelRequest) -> Option<Preprocess> {
    r.night_enhance
        .filter(|p| !p.is_none() && r.with_model.is_none())
}

/// The marker of a frame of `scene` in a labelers run of `r` whose labelers are `base`
/// ([`super::job::AutolabelJob`]'s list): on night and IR frames `+ mdv6-yolov9-c` and
/// `+ night-<mode>` when they apply, else `base`.
pub fn frame_labeler(base: &str, r: &AutolabelRequest, scene: &str) -> String {
    if !is_night(scene) || r.with_model.is_some() {
        return base.to_string();
    }
    with_extras(base, r.mdv6, enhancement(r))
}

/// The marker a labelers run of `r` writes on a frame of `scene` whose labelers are `base`, from what
/// the script reports for it: `enhanced` (None: a line of a script older than the option, which
/// falls back to the request, [`frame_labeler`]) and whether MegaDetector ran (`mdv6_ran`).
pub fn done_labeler(
    base: &str,
    r: &AutolabelRequest,
    scene: &str,
    enhanced: Option<bool>,
    mdv6_ran: bool,
) -> String {
    let Some(enhanced) = enhanced else {
        return frame_labeler(base, r, scene);
    };
    if !is_night(scene) || r.with_model.is_some() {
        return base.to_string();
    }
    with_extras(base, mdv6_ran, enhanced.then(|| enhancement(r)).flatten())
}

/// The one writer of a marker's night extras (read back by [`marker_covers`]): `base`, then
/// ` + mdv6-yolov9-c` when `mdv6`, then ` + night-<mode>` for `enhance`.
fn with_extras(base: &str, mdv6: bool, enhance: Option<Preprocess>) -> String {
    let mut s = base.to_string();
    if mdv6 {
        s.push_str(" + ");
        s.push_str(MDV6_MODEL);
    }
    if let Some(p) = enhance {
        s.push_str(&format!(" + night-{p}"));
    }
    s
}

/// A marker part that is a night extra, not a labeler.
fn is_extra(part: &str) -> bool {
    part == MDV6_MODEL || part.starts_with("night-")
}

/// Whether a frame whose marker says `found` needs no run that would write `wanted`: the same
/// labelers in the same order, and every night extra of `wanted` in `found` (more is fine).
pub fn marker_covers(found: &str, wanted: &str) -> bool {
    let split = |m: &str| -> (Vec<String>, Vec<String>) {
        m.split(" + ")
            .map(str::to_string)
            .partition(|p| !is_extra(p))
    };
    let (found_base, found_extra) = split(found);
    let (wanted_base, wanted_extra) = split(wanted);
    found_base == wanted_base && wanted_extra.iter().all(|e| found_extra.contains(e))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
