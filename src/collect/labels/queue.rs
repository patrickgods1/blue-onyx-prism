//! The review queue: the frames of `review-queue.jsonl` (and, with [`QueueSource::All`], every
//! indexed frame), filtered by bucket, scene, camera, the frame's time ([`TimeRange`]), object class
//! ([`frame_labels`]), review status and auto-label state ([`AutoFilter`]), and sorted by
//! uncertainty ([`Uncertainty`]): frames with likely boxes first, then fewer flagged boxes, then the
//! near-threshold margin, verifier disagreement, the number of suppressed boxes, then newest; or,
//! with [`Order::Recommended`] (the Review tab's default, set by its route alone), by recall need
//! divided by the event rank ([`super::need`], [`super::recommend`]), or by time
//! ([`Order::Newest`], [`Order::Oldest`]). Also the counts the Review
//! tab shows, and
//! [`labelled()`], every label file those filters select whichever queue it is in.
//!
//! The walks read a day folder at a time ([`by_day`], [`over_days`], one
//! [`Walker`](super::super::layout::Walker) per day folder)
//! on [`crate::parallel::walk_threads`] threads, and merge in a fixed order: the answers do not depend on
//! the threads. Nothing here writes.
//!
//! The parts, their items re-exported here for the callers outside:
//! - `filters`: what a caller asks for ([`Filters`]), read from a query; `range`: its time part
//!   ([`TimeRange`]) and the days a queue spans ([`DaySpan`]);
//! - `frame_classes`: the object classes of a frame and how sure it is of each ([`frame_labels`]);
//! - `balance`: what `balance=` weighs by ([`BalanceTally`]);
//! - `rank`: a listed frame ([`Item`]), its uncertainty, the orders and the frame after another
//!   ([`next_after`]);
//! - `walk`: the candidates and the walk that builds the queue ([`candidates`], [`build`],
//!   [`listed_map`]);
//! - `labelled`: walks over label files whichever queue they are in ([`labelled()`], [`reviewed_obs`]);
//! - `coverage`: where a folder's review stands ([`tally`]).

mod balance;
mod coverage;
mod filters;
mod frame_classes;
mod labelled;
mod range;
mod rank;
mod walk;

pub(super) use balance::ClassNeed;
pub use balance::{BALANCE_NEED_MAX, Balance, BalanceNeed, BalanceTally, Kept};
pub use coverage::{ClassCoverage, Tally, tally};
pub use filters::{AutoFilter, Filters, Order, QueueSource, StatusFilter};
pub use frame_classes::frame_labels;
pub(super) use frame_classes::{file_confidence, proposed_labels, reply_confidence};
pub(super) use labelled::over_days;
pub use labelled::{labelled, labelled_map, labelled_map_checked, reviewed_obs};
pub(super) use range::MsSpan;
pub use range::{DaySpan, TimeRange};
pub(super) use rank::SortKey;
pub use rank::{Item, Uncertainty, next_after, sort_by_time, sort_items};
#[cfg(test)]
pub(crate) use walk::build_legacy;
pub use walk::{
    Candidate, Counts, Queue, build, build_every_folder, candidates, candidates_checked,
};
pub(super) use walk::{by_day, day_of, index_candidates, listed_map, review_candidates};

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
