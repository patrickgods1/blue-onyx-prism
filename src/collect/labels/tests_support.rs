//! Test helpers shared by the label modules' tests.

use super::*;

/// A pending auto box of `label` at a fixed place.
pub(crate) fn auto_box(label: &str) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox: [10.0, 10.0, 50.0, 50.0],
        source: Source::Auto,
        score: Some(0.5),
        state: BoxState::Pending,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: AutoInfo::default(),
    }
}
