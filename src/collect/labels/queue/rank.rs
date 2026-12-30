//! A listed frame and its place: how uncertain it is ([`Uncertainty`]), the row the page gets
//! ([`Item`]), the uncertainty and time orders ([`sort_items`], [`sort_by_time`]) and the frame
//! after another ([`next_after`]). The Recommended order is [`super::super::recommend`]'s.

use super::super::super::record::{Bucket, Record};
use super::super::need::RecallNeed;
use super::super::{LabelFile, Status};
use super::balance::BalanceNeed;
use serde::Serialize;
use std::collections::BTreeMap;

/// The uncertainty of a frame from its sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Default)]
pub struct Uncertainty {
    /// Smallest `|top score - threshold|` over the labels (top over `raw`, which holds the
    /// suppressed boxes, and `below_threshold`); None = no box at all.
    pub margin: Option<f32>,
    /// The verifier disagreed with the model (bucket `disagreement`, or a rejected candidate).
    pub disagreement: bool,
    /// Boxes a rule or the verifier removed.
    pub suppressed: usize,
    /// The label file's `disagreement`: a re-label with a trained model disagrees with the
    /// reviewed labels. These frames come first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relabel: Option<String>,
    /// Pending auto-labeler boxes triaged `review`.
    pub auto_review: usize,
    /// Pending boxes likely real ([`super::super::AutoInfo::likely`]). These frames come first,
    /// most such boxes first, so the queue opens on frames worth a look rather than on the most
    /// false boxes.
    #[serde(skip_serializing_if = "is_zero")]
    pub likely_boxes: u32,
    /// Spot edits settled every box ([`super::super::repeats::repeats_only`]): these frames come
    /// last.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub repeats_only: bool,
    /// `auto=overlaps` only: the strongest suggestion on the frame
    /// ([`super::super::overlaps::frame_strength`], 0 = none). These frames come first, strongest
    /// first.
    #[serde(skip_serializing_if = "is_zero")]
    pub overlap_strength: u32,
    /// `auto=both` only: the frame's pending boxes `super::filters::AGREED_LABELERS` or more
    /// labelers found. These frames come first, most agreed boxes first.
    #[serde(skip_serializing_if = "is_zero")]
    pub agreed_boxes: u32,
    /// `auto=refine` only: the strongest live suggestion of the dataset check on the frame
    /// ([`super::super::refine::strength`], of `refine_kind` when given; 0 = none). These frames
    /// come first, strongest first.
    #[serde(skip_serializing_if = "is_zero")]
    pub refine_strength: u32,
    /// `auto=refine` only: how many suggestions of the dataset check on the frame are live (of
    /// `refine_kind` when given).
    #[serde(skip_serializing_if = "is_zero")]
    pub refine_open: u32,
    /// `balance=` only: how much the frame's class, scene and camera lack reviewed frames
    /// ([`super::BalanceTally::need`]). Higher scores come first, after the auto filters' own
    /// orders and before everything else but repeat-only frames, which stay last.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<BalanceNeed>,
    /// [`super::Order::Recommended`] only: the frame's recall need
    /// ([`super::super::need::RecallNeed`]), what the order sorts by after reopened and before
    /// repeat-only frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub need: Option<RecallNeed>,
}

fn is_zero(n: &u32) -> bool {
    *n == 0
}

impl Uncertainty {
    pub fn of(rec: &Record) -> Self {
        let mut top: BTreeMap<&str, f32> = BTreeMap::new();
        for d in rec.raw.iter().chain(&rec.below_threshold) {
            let t = top.entry(d.label.as_str()).or_insert(d.score);
            *t = t.max(d.score);
        }
        let margin = top
            .values()
            .map(|s| (s - rec.threshold).abs())
            .min_by(f32::total_cmp);
        let disagreement = rec.buckets.contains(&Bucket::Disagreement)
            || rec.matched.contains(&Bucket::Disagreement)
            || rec.verify.as_ref().is_some_and(|v| {
                v.candidates
                    .iter()
                    .any(|c| c.is(crate::verify::Outcome::Rejected))
            });
        Self {
            margin,
            disagreement,
            suppressed: rec.suppressed.len(),
            relabel: None,
            auto_review: 0,
            likely_boxes: 0,
            repeats_only: false,
            overlap_strength: 0,
            agreed_boxes: 0,
            refine_strength: 0,
            refine_open: 0,
            balance: None,
            need: None,
        }
    }

    /// Add what the frame's label file says: its re-label disagreement, the pending auto-labeler
    /// boxes triaged `review` and the likely ones among them.
    pub fn with_labels(mut self, labels: Option<&LabelFile>) -> Self {
        if let Some(l) = labels {
            self.relabel = l.disagreement.clone();
            self.auto_review = l
                .boxes
                .iter()
                .filter(|b| {
                    b.state == super::super::BoxState::Pending
                        && b.auto.triage == Some(super::super::Triage::Review)
                })
                .count();
            let likely = l
                .boxes
                .iter()
                .filter(|b| b.state == super::super::BoxState::Pending && b.auto.likely)
                .count();
            self.likely_boxes = u32::try_from(likely).unwrap_or(u32::MAX);
            self.repeats_only = super::super::repeats::repeats_only(l);
        }
        self
    }

    /// [`Self::margin`] in hundredths, [`u32::MAX`] without a box: what the orders sort by.
    pub(in crate::collect::labels) fn margin_hundredths(&self) -> u32 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a margin is a difference of scores in 0..=1, so 0..=100 hundredths"
        )]
        self.margin
            .map_or(u32::MAX, |m| (m.clamp(0.0, 1.0) * 100.0).round() as u32)
    }

    /// Sort key, most uncertain first: the strongest overlap suggestion (`auto=overlaps` only), the
    /// most agreed boxes (`auto=both` only), the strongest suggestion of the dataset check
    /// (`auto=refine` only), repeat-only frames last of all, then the highest balance need
    /// (`balance=` only), then a re-label disagreement, then the most likely boxes, fewer flagged
    /// boxes (17 flagged boxes on a frame with no likely one are mostly false: an empty yard must
    /// not open the queue), then the margin in hundredths (no box last), verifier disagreement,
    /// more suppressed boxes.
    pub(in crate::collect::labels) fn key(&self) -> SortKey {
        let m = self.margin_hundredths();
        (
            std::cmp::Reverse(self.overlap_strength),
            std::cmp::Reverse(self.agreed_boxes),
            std::cmp::Reverse(self.refine_strength),
            self.repeats_only,
            std::cmp::Reverse(self.balance.as_ref().map_or(0, |b| b.score)),
            self.relabel.is_none(),
            std::cmp::Reverse(self.likely_boxes),
            self.auto_review,
            m,
            !self.disagreement,
            std::cmp::Reverse(self.suppressed),
        )
    }
}

/// What [`Uncertainty::key`] sorts by: a lexicographic key reads best as one tuple.
pub(in crate::collect::labels) type SortKey = (
    std::cmp::Reverse<u32>,
    std::cmp::Reverse<u32>,
    std::cmp::Reverse<u32>,
    bool,
    std::cmp::Reverse<u32>,
    bool,
    std::cmp::Reverse<u32>,
    usize,
    u32,
    bool,
    std::cmp::Reverse<usize>,
);

/// One frame of the sorted queue.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Item {
    pub frame: String,
    pub timestamp: String,
    pub scene: String,
    pub camera: String,
    pub model: String,
    pub buckets: Vec<Bucket>,
    pub status: Status,
    pub queued: bool,
    #[serde(flatten)]
    pub uncertainty: Uncertainty,
    /// [`super::Order::Recommended`] only: the frame's place in its event, 0 = the first frame of
    /// the event to review ([`super::super::recommend`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_rank: Option<u32>,
    /// A random pick ([`super::super::recommend::random_slots`]: the Review tab's default view
    /// only): a frame of the fixed pool, served in its slot whatever it shows. The page saves it
    /// with `review_pick: random` ([`super::super::ReviewPick`]).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub random_pick: bool,
}

/// Sort most uncertain first ([`Uncertainty::key`]), then newest, then by path.
pub fn sort_items(items: &mut [Item]) {
    items.sort_by(|a, b| {
        a.uncertainty
            .key()
            .cmp(&b.uncertainty.key())
            .then_with(|| b.timestamp.cmp(&a.timestamp))
            .then_with(|| a.frame.cmp(&b.frame))
    });
}

/// Sort by [`Item::timestamp`], `newest` first ([`super::Order::Newest`]) or oldest first
/// ([`super::Order::Oldest`]), then by path either way. Nothing else counts: a time order is the
/// reviewer's choice over the uncertainty and the auto filters' orders.
pub fn sort_by_time(items: &mut [Item], newest: bool) {
    items.sort_by(|a, b| {
        let time = a.timestamp.cmp(&b.timestamp);
        if newest { time.reverse() } else { time }.then_with(|| a.frame.cmp(&b.frame))
    });
}

/// The item after `after` in `items` with its index: when `after` is the last one, the first
/// again with `wrapped` = true (even `after` itself in a one-item list). When `after` is None or
/// not listed: `then` itself when it is listed (the frame that was next after one a save took
/// out of the list, so the reviewer keeps their place), else the first one. None only for an
/// empty list.
pub fn next_after<'a>(
    items: &'a [Item],
    after: Option<&str>,
    then: Option<&str>,
) -> Option<(usize, &'a Item, bool)> {
    let find = |name: Option<&str>| name.and_then(|n| items.iter().position(|i| i.frame == n));
    match find(after) {
        Some(p) if p + 1 < items.len() => items.get(p + 1).map(|i| (p + 1, i, false)),
        Some(_) => items.first().map(|i| (0, i, true)),
        None => match find(then) {
            Some(p) => items.get(p).map(|i| (p, i, false)),
            None => items.first().map(|i| (0, i, false)),
        },
    }
}
