//! The Recommended review order, the default of `GET /v1/review/next` (no `auto=`, no `balance=`;
//! [`super::queue::Order::Recommended`]): the frames of the highest recall need first
//! ([`super::need`]), divided by the event rank (`need / (1 + rank · P)`, [`super::need::visit_score`];
//! P is 1/4 in a visit of a rare or catch-up class, so it serves more of its poses), in bands of
//! [`super::need::NEED_BAND`] so uncertainty decides within a band, then the uncertainty keys of
//! [`super::queue::Uncertainty::key`] from the likely boxes on. Reopened frames (a re-label
//! disagreement) come first and repeat-only frames last, as in the uncertainty order.
//!
//! An event is one camera's activity: the frames of one day folder (`<scene>/<camera>/<date>`, so
//! an event ends at UTC midnight and at a scene change) whose times are at most [`EVENT_GAP_S`]
//! apart, spanning at most [`EVENT_MAX_S`] from its first frame. A frame with no readable time,
//! and an imported frame without a real time within its source ([`own_event`]: an image-folder
//! import carries file times, and its frames were already spread out when chosen), is an event of
//! its own; a frame of an imported video has a real time (the video's start plus its offset) and
//! joins events like a collected one. Events are built over the
//! frames the queue counts (every filter but status and auto), not those it lists, so an event
//! does not split as its frames are reviewed: a frame's event rank is the decided frames of its
//! event that the queue does not list, plus the listed frames of its event ahead of it.
//!
//! Random picks: one served slot in [`RANDOM_EVERY`] is a frame of a fixed pool chosen by a hash
//! of its path alone ([`in_pool`]), whatever it shows, so the held-out frames drawn from reviewed
//! ones include frames nobody chose. Only the Review tab's default view has them
//! ([`random_slots`]); [`interleave`] places them on top of the order [`arrange`] gives the rest.
//!
//! Pure: both the walk ([`super::queue::build`]) and the review index call [`Events::add_day`],
//! [`arrange`] and [`interleave`] on what they read, so their orders are one. [`arrange`] returns
//! the order as indices, for the random slots on top of it.

use super::Status;
use super::need::{NEED_BAND, visit_score};
use super::queue::{Filters, Order, StatusFilter, Uncertainty};
use crate::collect::record::Record;
use std::cmp::{Ordering, Reverse};

/// Most seconds between two frames of one event.
pub const EVENT_GAP_S: i64 = 60;
/// Most seconds from an event's first frame to its last.
pub const EVENT_MAX_S: i64 = 600;
/// The sidecar `model` of an imported frame (`training::import`): an event of its own unless it
/// has a real time within its source ([`own_event`]).
pub const IMPORT_MODEL: &str = "import";
/// The `provenance.kind` of a frame imported from an image folder: its time is the file's.
pub const IMAGE_KIND: &str = "image";

/// The frame of sidecar `rec` is an event of its own: an import ([`IMPORT_MODEL`]) without a real
/// time within its source. An image import's time is the file's modification time, and an import
/// with no provenance or no `time_offset_s` says nothing better; a frame of a video (also a URL or
/// a dataset import) with an offset has the video's start plus the offset, a real time. The walk
/// and the review index both call this, so they agree.
pub fn own_event(rec: &Record) -> bool {
    rec.model == IMPORT_MODEL
        && rec
            .provenance
            .as_ref()
            .is_none_or(|p| p.kind == IMAGE_KIND || p.time_offset_s.is_none())
}

const GAP_MS: i64 = EVENT_GAP_S * 1000;
const MAX_MS: i64 = EVENT_MAX_S * 1000;

/// Milliseconds since the Unix epoch of a sidecar's `timestamp` (`2026-10-22T12:34:56.789Z`,
/// [`crate::collect::utc_rfc3339`], or without the milliseconds), else any RFC 3339 time; None
/// when it is none.
pub fn event_ms(ts: &str) -> Option<i64> {
    fixed_layout(ts.as_bytes()).or_else(|| {
        chrono::DateTime::parse_from_rfc3339(ts)
            .ok()
            .map(|t| t.timestamp_millis())
    })
}

/// `YYYY-MM-DDTHH:MM:SS[.mmm]Z` with valid fields, without a parser: the layout every sidecar
/// has. Anything else (another zone, other digits, a leap second) is chrono's.
fn fixed_layout(b: &[u8]) -> Option<i64> {
    let millis = match b.len() {
        20 => false,
        24 => true,
        _ => return None,
    };
    let num = |from: usize, len: usize| -> Option<i64> {
        let digits = b.get(from..from + len)?;
        digits.iter().try_fold(0i64, |n, d| {
            d.is_ascii_digit().then(|| n * 10 + i64::from(d - b'0'))
        })
    };
    let at = |i: usize, c: u8| b.get(i) == Some(&c);
    if !(at(4, b'-') && at(7, b'-') && at(10, b'T') && at(13, b':') && at(16, b':')) {
        return None;
    }
    let (year, month, day) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    let (hour, minute, second) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    let ms = if millis {
        if !(at(19, b'.') && at(23, b'Z')) {
            return None;
        }
        num(20, 3)?
    } else {
        if !at(19, b'Z') {
            return None;
        }
        0
    };
    if !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return None;
    }
    let days = days_from_civil(year, month, day);
    Some(((days * 24 + hour) * 60 + minute) * 60_000 + second * 1000 + ms)
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days from 1970-01-01 of a proleptic Gregorian date (H. Hinnant's `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// A frame of one day folder that the queue counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    /// [`event_ms`] of its sidecar's time.
    pub ms: Option<i64>,
    /// An event of its own ([`own_event`]).
    pub alone: bool,
    /// Reviewed or skipped.
    pub decided: bool,
    /// Its index among the listed frames, when the queue lists it.
    pub listed: Option<usize>,
}

/// The events of the counted frames, as far as the order needs them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Events {
    /// Per event: its decided frames the queue does not list.
    decided: Vec<u32>,
    /// (event, listed index) of every listed frame.
    listed: Vec<(usize, usize)>,
}

/// The events of one day folder's frames of times `ms` (None: no time, or an event of its own):
/// per frame, in their order, its event's number from 0 (in time order of the events' first
/// frames; frames without a time after them). The order the frames come in changes no event.
pub fn chain(ms: &[Option<i64>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..ms.len()).collect();
    let at = |i: usize| ms.get(i).copied().flatten();
    // Frames that chain first, by time; the ones alone after them.
    order.sort_by_key(|&i| (at(i).is_none(), at(i), i));
    let mut out = vec![0usize; ms.len()];
    // (first, last) time of the open event.
    let mut open: Option<(i64, i64)> = None;
    let mut events = 0usize;
    for i in order {
        let t = at(i);
        let joins = match (t, open) {
            (Some(t), Some((first, last))) => {
                t.saturating_sub(last) <= GAP_MS && t.saturating_sub(first) <= MAX_MS
            }
            _ => false,
        };
        if joins {
            open = open.map(|(first, last)| (first, t.unwrap_or(last)));
        } else {
            events += 1;
            open = t.map(|t| (t, t));
        }
        if let Some(o) = out.get_mut(i) {
            *o = events - 1;
        }
    }
    out
}

impl Events {
    /// Add the events of one day folder's counted frames ([`chain`]).
    pub fn add_day(&mut self, members: &mut [Member]) {
        let times: Vec<Option<i64>> = members.iter().map(|m| m.ms.filter(|_| !m.alone)).collect();
        let of = chain(&times);
        let base = self.decided.len();
        let count = of.iter().copied().max().map_or(0, |m| m + 1);
        self.decided.extend(std::iter::repeat_n(0, count));
        for (m, e) in members.iter().zip(of) {
            let event = base + e;
            match m.listed {
                Some(i) => self.listed.push((event, i)),
                None if m.decided => {
                    if let Some(n) = self.decided.get_mut(event) {
                        *n = n.saturating_add(1);
                    }
                }
                None => {}
            }
        }
    }

    /// How many events there are (with or without a listed frame).
    pub fn len(&self) -> usize {
        self.decided.len()
    }

    pub fn is_empty(&self) -> bool {
        self.decided.is_empty()
    }
}

/// What the Recommended order sorts by: repeat-only frames last, reopened frames first, then the
/// need band after the visit divisor (highest first), the likely boxes (most first), the flagged
/// boxes (fewest first), the margin in hundredths (no box last), verifier disagreement, suppressed
/// boxes (most first).
pub type Key = (
    bool,
    bool,
    Reverse<u32>,
    Reverse<u32>,
    usize,
    u32,
    bool,
    Reverse<usize>,
);

/// A listed frame's need ([`super::need::RecallNeed::score`]) and whether its visit expands
/// ([`super::need::Scorer::expands`]): what the event rank divides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Visit {
    pub score: u32,
    pub expanded: bool,
}

impl Visit {
    /// The band at event rank `rank` ([`visit_score`] / [`NEED_BAND`]).
    fn band(self, rank: u32) -> u32 {
        visit_score(self.score, rank, self.expanded) / NEED_BAND
    }
}

/// The key of a frame of uncertainty `u` and need `visit` at event rank 0.
pub fn key(u: &Uncertainty, visit: Visit) -> Key {
    (
        u.repeats_only,
        u.relabel.is_none(),
        Reverse(visit.band(0)),
        Reverse(u.likely_boxes),
        u.auto_review,
        u.margin_hundredths(),
        !u.disagreement,
        Reverse(u.suppressed),
    )
}

/// `k` (of need `visit`) at the event rank `rank`.
fn ranked(mut k: Key, visit: Visit, rank: u32) -> Key {
    k.2 = Reverse(visit.band(rank));
    k
}

/// The Recommended order of the listed frames: `keys` are their [`key`]s at rank 0 of their needs
/// `visits`, `tie` orders two of them that have the same key (newest first, then by path: no two
/// are equal). Each listed frame's rank is its event's decided frames plus the listed frames of
/// its event ahead of it by the key at rank 0, so the rank is well defined; the order is then by
/// the key at that rank. The frames' indices in order, each with its event rank.
pub fn arrange(
    events: &Events,
    keys: &[Key],
    visits: &[Visit],
    tie: &dyn Fn(usize, usize) -> Ordering,
) -> Vec<(usize, u32)> {
    let base = |i: usize| keys.get(i).copied().unwrap_or_default();
    let visit = |i: usize| visits.get(i).copied().unwrap_or_default();
    let mut ranks = vec![0u32; keys.len()];
    let mut by_event = events.listed.clone();
    by_event.sort_unstable_by(|&(ea, a), &(eb, b)| {
        ea.cmp(&eb)
            .then_with(|| base(a).cmp(&base(b)))
            .then_with(|| tie(a, b))
    });
    for run in by_event.chunk_by(|x, y| x.0 == y.0) {
        let decided = run
            .first()
            .and_then(|(e, _)| events.decided.get(*e))
            .copied()
            .unwrap_or(0);
        for (ahead, (_, i)) in run.iter().enumerate() {
            if let Some(r) = ranks.get_mut(*i) {
                *r = decided.saturating_add(u32::try_from(ahead).unwrap_or(u32::MAX));
            }
        }
    }
    let rank = |i: usize| ranks.get(i).copied().unwrap_or(0);
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        ranked(base(a), visit(a), rank(a))
            .cmp(&ranked(base(b), visit(b), rank(b)))
            .then_with(|| tie(a, b))
    });
    order.into_iter().map(|i| (i, rank(i))).collect()
}

/// The Recommended order before the need model (event rank as a strict tier, then the balance of
/// class, scene and camera in bands of 250), kept for tests alone: the real-data comparison of the
/// two orders (`server::review::order_eval`).
#[cfg(test)]
pub(crate) mod legacy {
    use super::{Events, Ordering, Reverse, Uncertainty};

    pub(crate) const BALANCE_BAND: u32 = 250;

    pub(crate) type Key = (
        bool,
        bool,
        u32,
        Reverse<u32>,
        Reverse<u32>,
        usize,
        u32,
        bool,
        Reverse<usize>,
    );

    /// The old key of `u` (its `balance`, every dimension) at event rank `rank`.
    pub(crate) fn key(u: &Uncertainty, rank: u32) -> Key {
        (
            u.repeats_only,
            u.relabel.is_none(),
            rank,
            Reverse(u.balance.as_ref().map_or(0, |b| b.score) / BALANCE_BAND),
            Reverse(u.likely_boxes),
            u.auto_review,
            u.margin_hundredths(),
            !u.disagreement,
            Reverse(u.suppressed),
        )
    }

    /// The old `arrange`.
    pub(crate) fn arrange(
        events: &Events,
        keys: &[Key],
        tie: &dyn Fn(usize, usize) -> Ordering,
    ) -> Vec<(usize, u32)> {
        let base = |i: usize| keys.get(i).copied().unwrap_or_default();
        let mut ranks = vec![0u32; keys.len()];
        let mut by_event = events.listed.clone();
        by_event.sort_unstable_by(|&(ea, a), &(eb, b)| {
            ea.cmp(&eb)
                .then_with(|| base(a).cmp(&base(b)))
                .then_with(|| tie(a, b))
        });
        for run in by_event.chunk_by(|x, y| x.0 == y.0) {
            let decided = run
                .first()
                .and_then(|(e, _)| events.decided.get(*e))
                .copied()
                .unwrap_or(0);
            for (ahead, (_, i)) in run.iter().enumerate() {
                if let Some(r) = ranks.get_mut(*i) {
                    *r = decided.saturating_add(u32::try_from(ahead).unwrap_or(u32::MAX));
                }
            }
        }
        let rank = |i: usize| ranks.get(i).copied().unwrap_or(0);
        let ranked = |i: usize| {
            let mut k = base(i);
            k.2 = rank(i);
            k
        };
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_unstable_by(|&a, &b| ranked(a).cmp(&ranked(b)).then_with(|| tie(a, b)));
        order.into_iter().map(|i| (i, rank(i))).collect()
    }
}

/// One served slot in this many is a random pick ([`interleave`]), and one frame in this many is
/// in the pool ([`in_pool`]).
pub const RANDOM_EVERY: u64 = 5;
/// Hashed before a frame's path ([`pool_hash`]): another salt is another pool, so it changes only
/// for a reviewed reason (the frames already marked would no longer be pool frames).
pub const RANDOM_SALT: &str = "bop-random-pick-v1/";

// The pin test (`the_pool_hash_is_pinned`) spells the hash out from its constants.
#[cfg(test)]
use crate::collect::hash::{FNV_OFFSET, FNV_PRIME};

/// FNV-1a 64 of [`RANDOM_SALT`] and then the bytes `rel` of a frame's path
/// (`<scene>/<camera>/<date>/<stem>.jpg`, forward slashes, as `Item.frame`), for a caller that
/// builds no string: [`pool_hash`] of the same path.
pub fn pool_hash_bytes(rel: impl IntoIterator<Item = u8>) -> u64 {
    crate::collect::hash::fnv1a64(RANDOM_SALT.bytes().chain(rel))
}

/// [`pool_hash_bytes`] of the frame path `rel`.
pub fn pool_hash(rel: &str) -> u64 {
    pool_hash_bytes(rel.bytes())
}

/// The frame `rel` is in the random-pick pool: its [`pool_hash`] is a multiple of
/// [`RANDOM_EVERY`]. Fixed by the path alone, so nothing a model or a reviewer does moves a frame
/// in or out. A reopened frame of the pool still takes no random slot ([`is_pool_frame`]).
pub fn in_pool(rel: &str) -> bool {
    pool_hash(rel).is_multiple_of(RANDOM_EVERY)
}

/// A listed frame of [`pool_hash`] `hash` takes the random slots: in the pool and not `reopened`
/// (a re-label disagreement keeps its place first in the order).
pub fn is_pool_frame(hash: u64, reopened: bool) -> bool {
    !reopened && hash.is_multiple_of(RANDOM_EVERY)
}

/// The queue `f` has random slots: the Review tab's default view alone, the Recommended order of
/// the unreviewed frames with no scene, camera, time, class, bucket, auto or balance filter. Any
/// of those but the time would make the picks depend on what the frames show. `source` (the
/// review queue, or every frame) is allowed: it is the population the picks are random among,
/// not a choice by content. A time range is a choice of population too, but training scores the
/// random picks apart (`heldout:random`) as a sample of the whole default view, so a window of
/// days or hours (a reviewer working through last week first) must not pick them.
pub fn random_slots(f: &Filters) -> bool {
    f.order == Order::Recommended
        && f.status == StatusFilter::Is(Status::Unreviewed)
        && f.bucket.is_none()
        && f.scene.is_none()
        && f.camera.is_none()
        && f.range.is_any()
        && f.label.is_empty()
        && f.auto.is_none()
        && f.refine_kind.is_none()
        && f.balance.is_none()
}

/// The served order of `rest` (the listed frames out of the pool, in [`arrange`]'s order) and
/// `pool` (the pool frames, by ascending [`pool_hash`], then path) when `decided` frames of the
/// counted ones are reviewed or skipped: slot `i` (0-based) is a random slot when
/// `(decided + i) % RANDOM_EVERY == RANDOM_EVERY - 1`. A random slot takes the next pool frame,
/// any other slot the next of `rest`; when one side runs out, the other fills its slots. Each
/// index comes with whether it is a pool frame, a random pick whichever slot it fills: its hash
/// chose it either way.
///
/// A save or a skip of the first frame removes it and adds one to `decided`, so every frame after
/// it keeps its slot: the frames the page loaded ahead stay the ones served.
pub fn interleave(rest: &[usize], pool: &[usize], decided: u64) -> Vec<(usize, bool)> {
    let mut out = Vec::with_capacity(rest.len() + pool.len());
    let (mut rest, mut pool) = (rest.iter().copied(), pool.iter().copied());
    let mut phase = decided % RANDOM_EVERY;
    loop {
        let (from_rest, from_pool) = if phase == RANDOM_EVERY - 1 {
            (None, pool.next())
        } else {
            (rest.next(), None)
        };
        let next = from_rest
            .map(|i| (i, false))
            .or_else(|| from_pool.map(|i| (i, true)))
            .or_else(|| rest.next().map(|i| (i, false)))
            .or_else(|| pool.next().map(|i| (i, true)));
        let Some(slot) = next else {
            return out;
        };
        out.push(slot);
        phase = (phase + 1) % RANDOM_EVERY;
    }
}

/// [`arrange`]'s `order` with the random slots ([`interleave`]): `pool_hash_of` is the
/// [`pool_hash`] of a listed frame that takes them ([`is_pool_frame`]), None for any other, and
/// `path` orders two pool frames of the same hash. Each index with its event rank and whether it
/// is a random pick.
pub fn with_random_slots(
    order: &[(usize, u32)],
    pool_hash_of: &dyn Fn(usize) -> Option<u64>,
    path: &dyn Fn(usize, usize) -> Ordering,
    decided: u64,
) -> Vec<(usize, u32, bool)> {
    // `order` holds the indices 0..order.len(), each once.
    let mut rank = vec![0u32; order.len()];
    let (mut rest, mut pool) = (Vec::with_capacity(order.len()), Vec::new());
    for &(i, r) in order {
        if let Some(at) = rank.get_mut(i) {
            *at = r;
        }
        match pool_hash_of(i) {
            Some(h) => pool.push((h, i)),
            None => rest.push(i),
        }
    }
    pool.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| path(a.1, b.1)));
    let pool: Vec<usize> = pool.into_iter().map(|(_, i)| i).collect();
    interleave(&rest, &pool, decided)
        .into_iter()
        .map(|(i, random)| (i, rank.get(i).copied().unwrap_or(0), random))
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
