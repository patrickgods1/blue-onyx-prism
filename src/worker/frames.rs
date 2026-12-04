//! The byte budget of decoded frames kept past their preprocessing (S2b). A request's decoded
//! frame is dropped on the prep pool unless the model needs it afterwards: to save the image
//! (`save_image_path`), to hand it to the night model (`night_model`) or to crop it for the
//! verifier (`verify`). A kept frame then waits in queues (the worker's look-ahead, the night
//! model's channel, the verify lane, the save thread), and at 24 MP a frame is 72 MB of RGB:
//! without a bound, a burst of large frames held that way reaches many GiB though every upload
//! fit the upload budget (`server::body_budget`).
//!
//! Every kept frame is a [`Kept`], which holds a [`Charge`] of [`FRAMES`] for its buffer's
//! capacity until it drops; crops for the verifier and the copy that goes to it are charged the
//! same way. The night model's queue holds only [`Kept`] frames, so it is bounded in bytes by
//! the same budget. A frame the budget has no room for is not kept: the request is still
//! answered, without the extra work (no night model, no verifier check, no saved image), and
//! [`note_not_kept`] warns through its own throttle.
//!
//! [`FRAME_BUDGET`] (1 GiB) is the upload budget's size: Blue Iris frames (a few MP each) keep
//! far below it, a hostile burst of 24 MP frames reaches it at about 14 frames.

use crate::image::RgbImage;
use crate::logthrottle::Throttle;
use crate::server::body_budget::{Charge, UploadBudget};
use std::ops::{Deref, DerefMut};
use tracing::warn;

/// Bytes of decoded frames kept at once, across every model.
pub(crate) const FRAME_BUDGET: usize = 1024 * 1024 * 1024;

/// The process-wide budget of kept frames.
pub(crate) static FRAMES: UploadBudget = UploadBudget::new(FRAME_BUDGET);

/// Rate limit of [`note_not_kept`]'s warning (its own: a burst repeats it per frame).
static NOT_KEPT_WARNS: Throttle = Throttle::new(crate::logthrottle::DEFAULT_EVERY);

/// A decoded frame kept past its preprocessing, holding its bytes of a budget ([`FRAMES`] in
/// the service) until it drops.
#[derive(Debug)]
pub struct Kept {
    img: RgbImage,
    /// None only for frames made by tests ([`Kept::unaccounted`]).
    _charge: Option<Charge>,
}

impl Kept {
    /// Keep `img`, charging its buffer's capacity to `budget`; `img` back when it has no room
    /// (not counted here: only a frame some work needed is a refusal, [`note_not_kept`]).
    pub(crate) fn charge(img: RgbImage, budget: &'static UploadBudget) -> Result<Self, RgbImage> {
        let mut charge = budget.charge();
        if !charge.add(img.rgb.capacity()) {
            return Err(img);
        }
        Ok(Self {
            img,
            _charge: Some(charge),
        })
    }

    /// The frame, its bytes given back to the budget.
    #[cfg(test)]
    pub(crate) fn into_image(self) -> RgbImage {
        self.img
    }

    /// The frame and its charge, apart (the prep pool, which keeps a charged frame as it is).
    pub(crate) fn into_parts(self) -> (RgbImage, Option<Charge>) {
        (self.img, self._charge)
    }

    /// `img` with `charge`, from [`Self::into_parts`].
    pub(crate) fn from_parts(img: RgbImage, charge: Option<Charge>) -> Self {
        Self {
            img,
            _charge: charge,
        }
    }

    /// Whether the frame holds a charge (false only for a test's frame).
    #[cfg(test)]
    pub(crate) fn is_charged(&self) -> bool {
        self._charge.is_some()
    }

    /// A frame charged to nothing (tests).
    #[cfg(test)]
    pub(crate) fn unaccounted(img: RgbImage) -> Self {
        Self { img, _charge: None }
    }
}

impl Deref for Kept {
    type Target = RgbImage;
    fn deref(&self) -> &RgbImage {
        &self.img
    }
}

impl DerefMut for Kept {
    fn deref_mut(&mut self) -> &mut RgbImage {
        &mut self.img
    }
}

impl PartialEq<RgbImage> for Kept {
    fn eq(&self, other: &RgbImage) -> bool {
        self.img == *other
    }
}

/// Count (in `budget`'s refusals) and warn (throttled, [`NOT_KEPT_WARNS`]) that `model`'s
/// request `request_id` was answered without work that needed its frame, because the frame
/// budget was full. Called only when the frame was needed (a day frame kept in case it was a
/// night one lost nothing).
pub(crate) fn note_not_kept(model: &str, request_id: &str, budget: &UploadBudget) {
    budget.note_rejected();
    if let Some(dropped) = NOT_KEPT_WARNS.allow(crate::logthrottle::process_ms()) {
        warn!(
            model,
            request_id,
            frames_mb = budget.used() / (1024 * 1024),
            limit_mb = budget.limit() / (1024 * 1024),
            similar_since_last_warning = dropped,
            "decoded frames kept for saving, the night model or the verifier hold the most memory \
             allowed: this request is answered without them (no saved image, night model or \
             verifier check); many large frames arrive faster than they are handled"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::server::body_budget::leaked;

    fn frame(w: u32, h: u32) -> RgbImage {
        RgbImage {
            width: w,
            height: h,
            rgb: vec![7; (w * h * 3) as usize],
        }
    }

    #[test]
    fn a_kept_frame_holds_its_capacity_until_it_drops() {
        let budget = leaked(10_000);
        let a = Kept::charge(frame(40, 40), budget).unwrap();
        assert_eq!(budget.used(), 4800);
        assert!(a.is_charged());
        assert_eq!(a.width, 40);
        let b = Kept::charge(frame(40, 40), budget).unwrap();
        assert_eq!(budget.used(), 9600);
        let refused = Kept::charge(frame(40, 40), budget).unwrap_err();
        assert_eq!(
            (refused.width, budget.rejected()),
            (40, 0),
            "counted by the caller"
        );
        assert_eq!(budget.used(), 9600, "a refusal takes nothing");
        drop(a);
        assert_eq!(budget.used(), 4800);
        let (img, charge) = b.into_parts();
        let b = Kept::from_parts(img, charge);
        assert_eq!(budget.used(), 4800, "the charge moves with the parts");
        let img = b.into_image();
        assert_eq!((budget.used(), img.rgb.len()), (0, 4800));
    }
}
