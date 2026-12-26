//! The frames a combo is judged on, as [`super::assess`] reads them. Compare, Tune and the run
//! history all add theirs through [`Frames::push`], so a frame counts the same and lands in the
//! same cross-validation group in all three.

use super::assess::Input;
use super::goal::Goal;
use crate::benchmark::grade::Weights;
use crate::benchmark::metrics::EvalImage;
use crate::benchmark::report::ImageInfo;

/// The frames of one combo, counted classes only; every list has one entry per frame.
#[derive(Debug, Default)]
pub(super) struct Frames {
    /// Labels and predictions of the counted classes, in one label space.
    pub images: Vec<EvalImage>,
    /// The counted classes the frame's set labels.
    pub frame_classes: Vec<Vec<String>>,
    /// The cross-validation group ([`ImageInfo::group_key`]).
    pub groups: Vec<String>,
    /// The camera day ([`ImageInfo::camera_day`]).
    pub days: Vec<Option<String>>,
}

impl Frames {
    /// Add the frame `info` of the set `set`; `eval` is its evaluation input, of which only
    /// `classes` count.
    pub fn push(&mut self, set: &str, info: &ImageInfo, mut eval: EvalImage, classes: &[String]) {
        eval.gt.retain(|g| classes.contains(&g.label));
        eval.preds.retain(|p| classes.contains(&p.label));
        if let Some(a) = &mut eval.annotated {
            a.retain(|c| classes.contains(c));
        }
        self.frame_classes.push(
            classes
                .iter()
                .filter(|c| eval.annotates(c))
                .cloned()
                .collect(),
        );
        self.images.push(eval);
        self.groups.push(info.group_key(set));
        self.days.push(info.camera_day());
    }

    /// What the groups are, for a sentence that counts them.
    pub fn group_unit(&self) -> &'static str {
        match (
            self.days.iter().any(Option::is_some),
            self.days.iter().any(Option::is_none),
        ) {
            (true, false) => "camera days",
            (true, true) => "camera days and single images",
            _ => "images",
        }
    }

    /// What [`super::assess::assess`] reads of these frames.
    pub fn input<'a>(
        &'a self,
        classes: &'a [String],
        goal: &'a Goal,
        p50_ms: Option<f64>,
        weights: Weights,
        relative: bool,
    ) -> Input<'a> {
        Input {
            images: &self.images,
            frame_classes: &self.frame_classes,
            groups: &self.groups,
            days: &self.days,
            classes,
            goal,
            p50_ms,
            weights,
            relative,
        }
    }
}
