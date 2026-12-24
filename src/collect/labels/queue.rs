//! The review queue: the frames of `review-queue.jsonl` (and, with [`QueueSource::All`], every
//! indexed frame), filtered by bucket, scene, camera, the frame's time ([`TimeRange`]), object class
//! ([`frame_labels`]), review status and auto-label state ([`AutoFilter`]), and sorted by
//! uncertainty ([`Uncertainty`]): frames with likely boxes first, then fewer flagged boxes, then the
//! near-threshold margin, verifier disagreement, the number of suppressed boxes, then newest; or,
//! with [`Order::Recommended`] (the Review tab's default, set by its route alone), by recall need
//! divided by the event rank ([`super::need`], [`super::recommend`]), or by time
//! ([`Order::Newest`], [`Order::Oldest`]). Also the counts the Review
//! tab shows, and
//! [`labelled`], every label file those filters select whichever queue it is in.
//!
//! The walks read a day folder at a time ([`by_day`], [`over_days`], one [`Walker`] per day folder)
//! on [`parallel::walk_threads`] threads, and merge in a fixed order: the answers do not depend on
//! the threads. Nothing here writes.

use super::super::layout::{self, REVIEW_QUEUE_FILE, ReviewLine, Walker};
use super::super::record::{Bucket, IndexLine, Record};
use super::bulk::Wanted;
use super::need::{self, CellBox, CellTally, Need, NeedCounts, RecallNeed, Scorer, Steer};
use super::recommend;
use super::refine::Kind as RefineKind;
use super::{BoxState, Frame, LabelFile, Status, Triage};
use crate::parallel;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Which frames the queue draws from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QueueSource {
    /// `review-queue.jsonl` only (frames sent from the Collect tab).
    #[default]
    Queue,
    /// The queue plus every frame of the index files.
    All,
}

/// Status filter: one status, or any.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum StatusFilter {
    Is(Status),
    Any,
}

impl Default for StatusFilter {
    fn default() -> Self {
        StatusFilter::Is(Status::Unreviewed)
    }
}

/// What the auto-labeler left on a frame (`auto=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AutoFilter {
    /// At least one pending box triaged `review` (auto boxes, annotated model boxes, class
    /// suggestions).
    Review,
    /// The triage alone settles the frame ([`super::auto_accept_eligible`]).
    Accept,
    /// Auto-labelled ([`LabelFile::auto_run`]) and no box carries auto evidence: the run found
    /// nothing of the classes it looked for ([`super::AutoRun::classes`]; empty = the whole
    /// class list of the time), which says nothing about the other classes.
    Nothing,
    /// Never auto-labelled: no `auto_run` and no box with auto evidence (frames without a label
    /// file too).
    #[serde(rename = "none")]
    Never,
    /// Repeat-only: spot edits settled every box ([`super::repeats::repeats_only`]).
    Repeats,
    /// Stacked or overlapping boxes no reviewer has looked at ([`super::stacks::needs_look`]), any
    /// review status. With a class list ([`Filters::wanted`]) rejected and unwanted boxes do not
    /// count; [`AutoFilter::matches`] has none, so there every label counts. A frame without a
    /// label file is not listed: it is pre-filled, and a save rejects its pending duplicates.
    Overlaps,
    /// A pending box with [`AGREED_LABELERS`] or more `labelers` ([`agreed_boxes`]): likely real and
    /// still unsettled, so a decided box never counts. With a class list ([`Filters::wanted`]) boxes
    /// of unwanted classes do not count either; [`AutoFilter::matches`] has none, so there every
    /// label counts.
    Both,
    /// At least one box a labelers run or the size floor rule dismissed
    /// ([`LabelBox::is_dismissed`]), pending boxes or not: a frame left with only such boxes has
    /// nothing else to find it by.
    Dismissed,
    /// A suggestion of the dataset check a reviewer can act on ([`super::refine::live`]), any
    /// review status; of [`Filters::refine_kind`] only when that is set. Strongest first
    /// ([`super::refine::frame_strength`], item fields `refine_strength` and `refine_open`). With
    /// a class list ([`Filters::wanted`]) classes are spelled and filtered through it, as the
    /// Review tab shows them; [`AutoFilter::matches`] has none, so there every label counts. A
    /// frame without a label file is not listed: a check writes only to label files.
    Refine,
}

/// How many labelers make a box agreed ([`AutoFilter::Both`]).
const AGREED_LABELERS: usize = 2;

impl AutoFilter {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "review" => Some(AutoFilter::Review),
            "accept" => Some(AutoFilter::Accept),
            "nothing" => Some(AutoFilter::Nothing),
            "none" => Some(AutoFilter::Never),
            "repeats" => Some(AutoFilter::Repeats),
            "overlaps" => Some(AutoFilter::Overlaps),
            "both" => Some(AutoFilter::Both),
            "dismissed" => Some(AutoFilter::Dismissed),
            "refine" => Some(AutoFilter::Refine),
            _ => None,
        }
    }

    /// Whether a frame with `labels` (None = no label file) passes.
    pub fn matches(self, labels: Option<&LabelFile>) -> bool {
        let evidence = labels.is_some_and(|l| l.boxes.iter().any(|b| !b.auto.is_empty()));
        let ran = labels.is_some_and(|l| l.auto_run.is_some());
        match self {
            AutoFilter::Review => labels.is_some_and(has_auto_review),
            AutoFilter::Accept => labels.is_some_and(super::auto_accept_eligible),
            AutoFilter::Nothing => ran && !evidence,
            AutoFilter::Never => !ran && !evidence,
            AutoFilter::Repeats => labels.is_some_and(super::repeats::repeats_only),
            AutoFilter::Overlaps => labels.is_some_and(|l| super::stacks::needs_look(l, None)),
            AutoFilter::Both => labels.is_some_and(|l| agreed_boxes(l, None) > 0),
            AutoFilter::Dismissed => {
                labels.is_some_and(|l| l.boxes.iter().any(super::LabelBox::is_dismissed))
            }
            AutoFilter::Refine => labels.is_some_and(|l| refine_open(l, None, None).0 > 0),
        }
    }
}

/// The kinds `refine_kind=` names ([`Filters::refine_kind`]): every kind a check writes and a
/// reviewer can act on.
const REFINE_KINDS: [(&str, RefineKind); 4] = [
    ("add", RefineKind::Add),
    ("tighten", RefineKind::Tighten),
    ("relabel", RefineKind::Relabel),
    ("verify", RefineKind::Verify),
];

/// The live suggestions of `l` ([`super::refine::live`], with `wanted` when given), of `kind`
/// only when given: how many, and the strongest one's [`super::refine::strength`] (0 for none).
pub(crate) fn refine_open(
    l: &LabelFile,
    wanted: Option<&Wanted<'_>>,
    kind: Option<RefineKind>,
) -> (u32, u32) {
    super::refine::live(l, wanted)
        .iter()
        .filter(|x| kind.is_none_or(|k| x.suggestion.kind == k))
        .fold((0u32, 0u32), |(n, top), x| {
            (
                n.saturating_add(1),
                top.max(super::refine::strength(x.suggestion)),
            )
        })
}

/// A pending box triaged `review`.
fn has_auto_review(l: &LabelFile) -> bool {
    l.boxes
        .iter()
        .any(|b| b.state == BoxState::Pending && b.auto.triage == Some(Triage::Review))
}

/// The pending boxes of `l` with [`AGREED_LABELERS`] or more `labelers`, those of unwanted classes
/// left out when `wanted` is given.
fn agreed_boxes(l: &LabelFile, wanted: Option<&Wanted<'_>>) -> usize {
    l.boxes
        .iter()
        .filter(|b| b.state == BoxState::Pending && b.auto.labelers.len() >= AGREED_LABELERS)
        .filter(|b| wanted.is_none_or(|w| w.class_of(&b.label).is_some()))
        .count()
}

/// What `balance=` puts first ([`Filters::balance`]): frames of the classes, scenes and cameras
/// the fewest reviewed frames have, so the next reviews even out the dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Balance {
    pub class: bool,
    pub scene: bool,
    pub camera: bool,
}

impl Balance {
    /// Every dimension.
    pub const ALL: Self = Self {
        class: true,
        scene: true,
        camera: true,
    };

    /// From a comma list of `class`, `scene` and `camera` (empty items ignored): None when it names
    /// none. An unknown item is an error naming it.
    pub fn parse(s: &str) -> Result<Option<Self>, String> {
        let mut b = Self::default();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part {
                "class" => b.class = true,
                "scene" => b.scene = true,
                "camera" => b.camera = true,
                other => {
                    return Err(format!(
                        "balance: '{}' is not class, scene or camera",
                        other.escape_debug()
                    ));
                }
            }
        }
        Ok((b != Self::default()).then_some(b))
    }
}

/// The most a dimension of [`Balance`] adds to [`BalanceNeed::score`]: a value with no reviewed
/// frame while another has some.
pub const BALANCE_NEED_MAX: u32 = 1000;

/// How much `n` reviewed frames lack against `most`, the most any value of the dimension has:
/// [`BALANCE_NEED_MAX`] x (1 - n / most), rounded down; 0 when nothing is reviewed (every value
/// is as rare as the others).
fn lack(n: u64, most: u64) -> u32 {
    if most == 0 {
        return 0;
    }
    let short = most - n.min(most);
    u32::try_from(short * u64::from(BALANCE_NEED_MAX) / most).unwrap_or(BALANCE_NEED_MAX)
}

/// Reviewed frames per class, scene and camera: what [`Filters::balance`] weighs a frame against.
/// Over the frames [`Counts`] counts (the filters keep them, status and auto filters aside).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct BalanceTally {
    /// Reviewed frames with a training box of each wanted class (the class list's spelling).
    pub classes: BTreeMap<String, u64>,
    /// Reviewed frames with no training box of a wanted class: the negatives.
    pub empty: u64,
    pub scenes: BTreeMap<String, u64>,
    pub cameras: BTreeMap<String, u64>,
    /// Per camera, per wanted class: the reviewed frames a model or auto-labeler proposed the class
    /// on ([`proposed_labels`]), and how many of them kept it as a training box. A rejected
    /// proposal adds nothing to [`Self::classes`], so without this a camera that keeps proposing a
    /// false rare class would keep its frames first ([`Self::class_need`]).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub precision: BTreeMap<String, BTreeMap<String, Kept>>,
}

/// Reviewed frames on which a class was proposed, and those that kept it ([`BalanceTally::precision`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Kept {
    pub kept: u64,
    pub proposed: u64,
}

impl Kept {
    /// Below 1: the class need is weighed by `(kept + 2) / (proposed + 2)`, which is 1 exactly with
    /// no proposal and with every proposal kept.
    fn lowers(self) -> bool {
        self.kept < self.proposed
    }
}

/// The class part of a frame's [`BalanceNeed`]: its wanted class whose need, weighed by how sure
/// the frame is of it, is the highest.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ClassNeed {
    /// What the class lacks ([`lack`]) x [`Self::confidence`] / 100, rounded down.
    pub need: u32,
    /// None: no wanted class on the frame, weighed as an empty frame.
    pub class: Option<String>,
    pub reviewed: u64,
    /// How sure the frame is of [`Self::class`], in hundredths (100 without a class).
    pub confidence: u8,
    /// The camera's proposals of [`Self::class`] when they lowered the need (some were not kept).
    pub kept: Option<Kept>,
}

impl BalanceTally {
    /// Add `n` reviewed frames of `scene` and `camera` whose training boxes have the wanted
    /// classes `classes`, on which a model or auto-labeler proposed the wanted classes `proposed`.
    pub(super) fn add(
        &mut self,
        n: u64,
        scene: &str,
        camera: &str,
        classes: &BTreeSet<String>,
        proposed: &BTreeSet<String>,
    ) {
        for c in classes {
            *self.classes.entry(c.clone()).or_default() += n;
        }
        if classes.is_empty() {
            self.empty += n;
        }
        *self.scenes.entry(scene.to_string()).or_default() += n;
        *self.cameras.entry(camera.to_string()).or_default() += n;
        if !proposed.is_empty() {
            let of = self.precision.entry(camera.to_string()).or_default();
            for c in proposed {
                let k = of.entry(c.clone()).or_default();
                k.proposed += n;
                if classes.contains(c) {
                    k.kept += n;
                }
            }
        }
    }

    fn merge(&mut self, other: Self) {
        let Self {
            classes,
            empty,
            scenes,
            cameras,
            precision,
        } = other;
        for (k, n) in classes {
            *self.classes.entry(k).or_default() += n;
        }
        self.empty += empty;
        for (k, n) in scenes {
            *self.scenes.entry(k).or_default() += n;
        }
        for (k, n) in cameras {
            *self.cameras.entry(k).or_default() += n;
        }
        for (camera, of) in precision {
            let mine = self.precision.entry(camera).or_default();
            for (c, k) in of {
                let m = mine.entry(c).or_default();
                m.kept += k.kept;
                m.proposed += k.proposed;
            }
        }
    }

    /// The proposals of `class` on `camera`'s reviewed frames (none: zero both).
    fn kept(&self, camera: &str, class: &str) -> Kept {
        self.precision
            .get(camera)
            .and_then(|of| of.get(class))
            .copied()
            .unwrap_or_default()
    }

    /// The class part for a frame of `camera` with the wanted classes `classes` (each with how
    /// sure the frame is of it, in hundredths): the class whose need ([`lack`]) x confidence x the
    /// camera's kept share of its proposals is the highest, so a likely box of a rare class comes
    /// before an unlikely one (a review of a false box adds nothing to the class), and a camera
    /// whose proposals of the class were rejected stops putting its frames first; on a tie the one
    /// with fewer reviewed frames, then the first by name. The kept share is
    /// `(kept + 2) / (proposed + 2)` ([`Self::precision`]): 1 with no proposal reviewed, so a
    /// camera starts unweighed and a few rejects only lower it a little. Integer math, rounded
    /// down once. With no wanted class, the empty frames' count: the empty frames are a value of
    /// the class dimension, a dataset of reviewed cars and no negatives needs empty frames.
    pub(super) fn class_need(&self, classes: &BTreeMap<String, u8>, camera: &str) -> ClassNeed {
        let most = self
            .classes
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .max(self.empty);
        let mut best: Option<ClassNeed> = None;
        for (c, &sure) in classes {
            let sure = sure.min(100);
            let reviewed = self.classes.get(c).copied().unwrap_or(0);
            let kept = self.kept(camera, c);
            let need = weighed_need(lack(reviewed, most), sure, kept);
            if best.as_ref().is_none_or(|b| {
                (need, std::cmp::Reverse(reviewed)) > (b.need, std::cmp::Reverse(b.reviewed))
            }) {
                best = Some(ClassNeed {
                    need,
                    class: Some(c.clone()),
                    reviewed,
                    confidence: sure,
                    kept: kept.lowers().then_some(kept),
                });
            }
        }
        best.unwrap_or_else(|| ClassNeed {
            need: lack(self.empty, most),
            class: None,
            reviewed: self.empty,
            confidence: 100,
            kept: None,
        })
    }

    /// The need and reviewed frames of `value` in `of` (scenes or cameras).
    fn value_need(of: &BTreeMap<String, u64>, value: &str) -> (u32, u64) {
        let most = of.values().copied().max().unwrap_or(0);
        let n = of.get(value).copied().unwrap_or(0);
        (lack(n, most), n)
    }

    pub(super) fn scene_need(&self, scene: &str) -> (u32, u64) {
        Self::value_need(&self.scenes, scene)
    }

    pub(super) fn camera_need(&self, camera: &str) -> (u32, u64) {
        Self::value_need(&self.cameras, camera)
    }

    /// The need of a frame of `scene` and `camera` with the class part `class` (Some when `by`
    /// balances classes): each dimension of `by` adds its need.
    pub(super) fn need(
        &self,
        by: Balance,
        class: Option<ClassNeed>,
        scene: &str,
        camera: &str,
    ) -> BalanceNeed {
        let class = class.filter(|_| by.class);
        let scene = by.scene.then(|| self.scene_need(scene));
        let camera = by.camera.then(|| self.camera_need(camera));
        BalanceNeed {
            score: class.as_ref().map_or(0, |c| c.need)
                + scene.map_or(0, |s| s.0)
                + camera.map_or(0, |c| c.0),
            class_reviewed: class.as_ref().map(|c| c.reviewed),
            class_score: class
                .as_ref()
                .filter(|c| c.class.is_some())
                .map(|c| f32::from(c.confidence) / 100.0),
            class_kept: class.as_ref().and_then(|c| c.kept).map(|k| k.kept),
            class_proposed: class.as_ref().and_then(|c| c.kept).map(|k| k.proposed),
            class: class.and_then(|c| c.class),
            scene_reviewed: scene.map(|s| s.1),
            camera_reviewed: camera.map(|c| c.1),
        }
    }
}

/// A class's `lack` x `sure` / 100 x `(kept + 2) / (proposed + 2)`, rounded down once: the class
/// part of [`BalanceTally::class_need`]. Exactly `lack x sure / 100` with no proposal or every
/// proposal kept.
fn weighed_need(lack: u32, sure: u8, kept: Kept) -> u32 {
    let num = u128::from(lack) * u128::from(sure) * (u128::from(kept.kept) + 2);
    let den = 100 * (u128::from(kept.proposed) + 2);
    u32::try_from(num / den).unwrap_or(BALANCE_NEED_MAX)
}

/// Why `balance=` places a frame where it does ([`BalanceTally::need`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct BalanceNeed {
    /// Higher first: per dimension balanced by, [`BALANCE_NEED_MAX`] x (1 - the frame's value's
    /// reviewed frames / the most reviewed value's), summed; the class's part also x how sure
    /// the frame is of the class ([`Self::class_score`]) and x the camera's kept share of the
    /// class's proposals ([`Self::class_kept`]).
    pub score: u32,
    /// Balancing classes: the frame's wanted class with the highest need x confidence
    /// ([`BalanceTally::class_need`]); absent with `class_reviewed` = the frame has no wanted class
    /// and counts as an empty frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// Reviewed frames of [`Self::class`] (of empty frames without one).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_reviewed: Option<u64>,
    /// How sure the frame is of [`Self::class`], 0..=1 in hundredths: the best score of its
    /// pending boxes of the class, 1 for a decided box ([`file_confidence`]), the best prediction
    /// without a label file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_score: Option<f32>,
    /// Of the reviewed frames of the frame's camera on which a model or auto-labeler proposed
    /// [`Self::class`] ([`Self::class_proposed`]), those that kept it: both only when some were
    /// not kept, which lowered the class part by `(kept + 2) / (proposed + 2)`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_kept: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_proposed: Option<u64>,
    /// Reviewed frames of the frame's scene, balancing scenes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene_reviewed: Option<u64>,
    /// Reviewed frames of the frame's camera, balancing cameras.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_reviewed: Option<u64>,
}

/// How the queue sorts what it lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Order {
    /// Most uncertain first ([`Uncertainty::key`], [`sort_items`]), after the auto filters' own
    /// orders and `balance=`: what bulk actions, auto-label runs, previews and the CLI take.
    #[default]
    Uncertain,
    /// The recall need ([`super::need`]) divided by the event rank, in bands, then the uncertainty
    /// ([`super::recommend`]). Only `GET /v1/review/next` asks for it, without `auto=` and
    /// `balance=`; [`Filters::from_query`] never does.
    Recommended,
    /// Newest first: [`Item::timestamp`] descending, then the path ([`sort_by_time`]). Only `GET
    /// /v1/review/next` asks for it (`order=newest`, never with `balance=`); an `auto=` filter
    /// still narrows the list but its own order gives way.
    Newest,
    /// Oldest first: [`Item::timestamp`] ascending, then the path ([`sort_by_time`]); as
    /// [`Self::Newest`] otherwise.
    Oldest,
}

/// `date_from` / `date_to` (`YYYY-MM-DD`) with the optional `time_from` / `time_to` (`HH:MM`,
/// 24-hour): the frames a queue keeps by their own time, the sidecar's `timestamp`
/// ([`recommend::event_ms`]), read in a zone (the configured one, [`crate::clock::zone`], for
/// [`Filters::from_query`]). Not the day folder: a folder is named by the collector's zone when the
/// frame was written, which need not be today's (folders written under UTC hold a Pacific
/// evening in the next day's folder), and folders are never renamed.
///
/// The bounds are instants, resolved once by [`Self::parse`] ([`crate::clock::Zone::parse_wall`]:
/// at a fold the earlier instant, in a gap the wall time moved forward by the gap): from =
/// `date_from` at `time_from` (else 00:00), included; to = `date_to` at `time_to` plus one minute
/// (the whole To minute is in), else the next day's 00:00, excluded. Either end absent =
/// unbounded. A frame whose timestamp does not parse is out whenever an end is set. The zone
/// also reads [`DaySpan`] (`dates`), with or without an end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeRange {
    /// Unix milliseconds, included.
    from_ms: Option<i64>,
    /// Unix milliseconds, excluded.
    to_ms: Option<i64>,
    zone: crate::clock::Zone,
}

impl Default for TimeRange {
    /// Unbounded, days read in UTC (a [`Filters`] built by hand; [`Filters::from_query`] takes the
    /// configured zone).
    fn default() -> Self {
        Self::any_in(crate::clock::Zone::Utc)
    }
}

/// 23:59, where a To day given without a time ends (for comparing walls).
const LAST_MINUTE: chrono::NaiveTime = match chrono::NaiveTime::from_hms_opt(23, 59, 0) {
    Some(t) => t,
    None => chrono::NaiveTime::MIN,
};

/// The widest offsets from UTC a zone has (UTC+14, UTC-12), in milliseconds: a day folder named
/// by its day in any zone holds frames from `14 h` before that UTC day to `12 h` after it.
const EAST_MOST_MS: i64 = 14 * 3_600_000;
const WEST_MOST_MS: i64 = 12 * 3_600_000;
const DAY_MS: i64 = 86_400_000;

/// Which pass of a wall time that happens twice (a fold) a bound takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pass {
    First,
    Last,
}

/// The instant (unix milliseconds) of wall time `naive` in `zone`, and whether it exists: at a
/// fold its first or last pass (`pass`); in a gap (it never happens) the first instant after the
/// gap, with `false`. None only out of chrono's range.
///
/// The candidates are `naive` read with the offsets in effect a day before, at and a day after
/// [`crate::clock::Zone::parse_wall`]'s instant (no zone changes its offset twice within a day);
/// one that reads back as `naive` is a pass. With none, the gap's end is found by bisection
/// between a day before (its wall is before `naive`) and that instant (after the gap, so after
/// `naive`): the first millisecond whose wall time is past `naive`.
fn wall_instant(
    zone: crate::clock::Zone,
    naive: chrono::NaiveDateTime,
    pass: Pass,
) -> Option<(i64, bool)> {
    use chrono::{DateTime, TimeDelta, Utc};
    let near = zone.parse_wall(naive)?;
    let day = TimeDelta::days(1);
    let passes = [
        near.checked_sub_signed(day),
        Some(near),
        near.checked_add_signed(day),
    ]
    .into_iter()
    .flatten()
    .filter_map(|t| {
        let offset = i64::from(zone.offset_at(t).local_minus_utc());
        let at = naive
            .checked_sub_signed(TimeDelta::seconds(offset))?
            .and_utc();
        (zone.wall(at) == naive).then_some(at.timestamp_millis())
    });
    let found = match pass {
        Pass::First => passes.min(),
        Pass::Last => passes.max(),
    };
    if let Some(ms) = found {
        return Some((ms, true));
    }
    let wall_of = |ms: i64| DateTime::<Utc>::from_timestamp_millis(ms).map(|t| zone.wall(t));
    let (mut lo, mut hi) = (near.timestamp_millis() - DAY_MS, near.timestamp_millis());
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if wall_of(mid)? > naive {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some((hi, false))
}

/// `v` trimmed, None when absent or empty.
fn given(v: Option<&str>) -> Option<&str> {
    v.map(str::trim).filter(|v| !v.is_empty())
}

/// `HH:MM`, 24-hour, two digits each.
fn wall_time(t: &str) -> Option<chrono::NaiveTime> {
    let b = t.as_bytes();
    let two = |i: usize| -> Option<u32> {
        let (h, l) = (*b.get(i)?, *b.get(i + 1)?);
        (h.is_ascii_digit() && l.is_ascii_digit())
            .then(|| u32::from(h - b'0') * 10 + u32::from(l - b'0'))
    };
    if b.len() != 5 || b.get(2) != Some(&b':') {
        return None;
    }
    chrono::NaiveTime::from_hms_opt(two(0)?, two(3)?, 0)
}

impl TimeRange {
    /// No end, days read in `zone`.
    pub fn any_in(zone: crate::clock::Zone) -> Self {
        Self {
            from_ms: None,
            to_ms: None,
            zone,
        }
    }

    /// The range of `date_from` / `time_from` / `date_to` / `time_to` in `zone` (each trimmed;
    /// empty = not given). Errors name the field: not a `YYYY-MM-DD` date (or no such day), not an
    /// `HH:MM` time, a time without its date (`time_from: needs date_from`), or a From after the
    /// To (From and To the same minute keep that minute).
    ///
    /// Daylight saving: at a fold (a wall time that happens twice) From takes the first pass and
    /// To ends after the last; in a gap (a wall time that never happens) either end is the first
    /// instant after the gap, so a From of 02:30 on a spring-forward night in Los Angeles starts
    /// at 03:00 PDT and a To of 02:30 ends there. [`crate::clock::Zone::parse_wall`] stays as it
    /// is for its other callers.
    pub fn parse(
        date_from: Option<&str>,
        time_from: Option<&str>,
        date_to: Option<&str>,
        time_to: Option<&str>,
        zone: crate::clock::Zone,
    ) -> Result<Self, String> {
        let day = |field: &str, v: Option<&str>| -> Result<Option<chrono::NaiveDate>, String> {
            match given(v) {
                None => Ok(None),
                Some(d) => layout::date_ok(d)
                    .then(|| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                    .flatten()
                    .map(Some)
                    .ok_or_else(|| {
                        format!("{field}: '{}' is not a date (YYYY-MM-DD)", d.escape_debug())
                    }),
            }
        };
        let time = |field: &str, v: Option<&str>| -> Result<Option<chrono::NaiveTime>, String> {
            match given(v) {
                None => Ok(None),
                Some(t) => wall_time(t).map(Some).ok_or_else(|| {
                    format!(
                        "{field}: '{}' is not a time (HH:MM, 24-hour)",
                        t.escape_debug()
                    )
                }),
            }
        };
        let (df, tf) = (day("date_from", date_from)?, time("time_from", time_from)?);
        let (dt, tt) = (day("date_to", date_to)?, time("time_to", time_to)?);
        if df.is_none() && tf.is_some() {
            return Err("time_from: needs date_from (a time is of a day; pick a From day)".into());
        }
        if dt.is_none() && tt.is_some() {
            return Err("time_to: needs date_to (a time is of a day; pick a To day)".into());
        }
        let instant = |field: &str, wall: chrono::NaiveDateTime, pass: Pass| {
            wall_instant(zone, wall, pass).ok_or_else(|| format!("{field}: {wall} is out of range"))
        };
        // From: the first pass of its minute at a fold, the end of a gap it falls in.
        let from_ms = df
            .map(|d| {
                let wall = d.and_time(tf.unwrap_or_default());
                instant("date_from", wall, Pass::First).map(|(ms, _)| ms)
            })
            .transpose()?;
        let to_ms = match (dt, tt) {
            // To a minute: past its last pass at a fold; a minute a gap skips has no end of its
            // own, the range ends where the gap does.
            (Some(d), Some(t)) => {
                let (ms, exists) = instant("date_to", d.and_time(t), Pass::Last)?;
                Some(if exists { ms + 60_000 } else { ms })
            }
            // To a day: where the next day starts.
            (Some(d), None) => {
                let next = d
                    .succ_opt()
                    .ok_or_else(|| format!("date_to: {d} is out of range"))?;
                let (ms, _) = instant(
                    "date_to",
                    next.and_time(chrono::NaiveTime::MIN),
                    Pass::First,
                )?;
                Some(ms)
            }
            (None, _) => None,
        };
        // Refused by the walls the person picked (a To day alone ends at its 23:59), so a fold
        // that would let the instants pass cannot hide a From after the To; the instants follow
        // the walls, so they never cross otherwise.
        let from_wall = df.map(|d| d.and_time(tf.unwrap_or_default()));
        let to_wall = dt.map(|d| d.and_time(tt.unwrap_or(LAST_MINUTE)));
        let walls_cross = from_wall.zip(to_wall).is_some_and(|(f, t)| f > t);
        let instants_cross = from_ms.zip(to_ms).is_some_and(|(f, t)| f > t);
        if walls_cross || instants_cross {
            let at = |d: Option<chrono::NaiveDate>, t: Option<chrono::NaiveTime>| {
                let d = d
                    .map(|d| d.format("%Y-%m-%d").to_string())
                    .unwrap_or_default();
                match t {
                    Some(t) => format!("{d} {}", t.format("%H:%M")),
                    None => d,
                }
            };
            return Err(format!(
                "date_from: {} is after date_to {}; pick a From on or before the To",
                at(df, tf),
                at(dt, tt)
            ));
        }
        Ok(Self {
            from_ms,
            to_ms,
            zone,
        })
    }

    /// Whether a frame of time `ms` (unix milliseconds, None = its timestamp does not parse) is in
    /// the range: every frame without an end, else `from <= ms < to`.
    pub fn keeps_ms(&self, ms: Option<i64>) -> bool {
        if self.is_any() {
            return true;
        }
        ms.is_some_and(|ms| {
            self.from_ms.is_none_or(|f| ms >= f) && self.to_ms.is_none_or(|t| ms < t)
        })
    }

    /// Whether the day folder named `date` (`YYYY-MM-DD`) may hold a frame in the range: true
    /// without an end, for a name that is not a date, and when the instants a folder of that day
    /// covers in any zone (UTC-12 to UTC+14: from 14 h before that UTC day to 12 h after it)
    /// meet the range. A cheap skip ahead of the exact check of each frame's time
    /// ([`Self::keeps`]), which still decides: it never drops a frame a collector filed by its
    /// day in its own zone. [`build`] uses it; the Next walk ([`build_every_folder`]) does not.
    pub fn may_hold_folder(&self, date: &str) -> bool {
        if self.is_any() {
            return true;
        }
        let Some(day) = layout::date_ok(date)
            .then(|| chrono::NaiveDate::parse_from_str(date, "%Y-%m-%d").ok())
            .flatten()
        else {
            return true;
        };
        let start = day
            .and_time(chrono::NaiveTime::MIN)
            .and_utc()
            .timestamp_millis();
        let (lo, hi) = (start - EAST_MOST_MS, start + DAY_MS + WEST_MOST_MS);
        self.from_ms.is_none_or(|f| f < hi) && self.to_ms.is_none_or(|t| lo < t)
    }

    /// [`Self::keeps_ms`] of a sidecar `timestamp` (parsed only when an end is set).
    pub fn keeps(&self, timestamp: &str) -> bool {
        self.is_any() || self.keeps_ms(recommend::event_ms(timestamp))
    }

    /// No end set: every frame.
    pub fn is_any(&self) -> bool {
        self.from_ms.is_none() && self.to_ms.is_none()
    }

    /// The first instant in, unix milliseconds.
    pub fn from_ms(&self) -> Option<i64> {
        self.from_ms
    }

    /// The first instant past the range, unix milliseconds.
    pub fn to_ms(&self) -> Option<i64> {
        self.to_ms
    }

    /// The zone the bounds were read in, and [`DaySpan`] reads days in.
    pub fn zone(&self) -> crate::clock::Zone {
        self.zone
    }
}

/// The earliest and latest frame day of a queue, for the page's date inputs: `{"first":
/// "YYYY-MM-DD", "last": "YYYY-MM-DD"}`, the days in the filter's zone ([`TimeRange::zone`]) of
/// the earliest and latest sidecar time ([`recommend::event_ms`]) among the readable frames the
/// source, bucket, scene and camera filters keep, before the class, time, status and auto filters
/// (where the class list is gathered). A frame whose time does not parse plays no part.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DaySpan {
    pub first: String,
    pub last: String,
}

/// The earliest and latest time seen (unix milliseconds), on the way to a [`DaySpan`].
pub(super) type MsSpan = Option<(i64, i64)>;

impl DaySpan {
    /// `span` widened to `ms` (None: nothing).
    pub(super) fn widen(span: &mut MsSpan, ms: Option<i64>) {
        let Some(ms) = ms else { return };
        *span = Some(match *span {
            None => (ms, ms),
            Some((lo, hi)) => (lo.min(ms), hi.max(ms)),
        });
    }

    /// `a` and `b` together.
    pub(super) fn merge(a: MsSpan, b: MsSpan) -> MsSpan {
        match (a, b) {
            (Some((a0, a1)), Some((b0, b1))) => Some((a0.min(b0), a1.max(b1))),
            (a, None) => a,
            (None, b) => b,
        }
    }

    /// The days of `span` in `zone`.
    pub(super) fn of(span: MsSpan, zone: crate::clock::Zone) -> Option<Self> {
        let (lo, hi) = span?;
        let day = |ms: i64| {
            chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms).map(|t| zone.display_date(t))
        };
        Some(Self {
            first: day(lo)?,
            last: day(hi)?,
        })
    }
}

/// Queue filters (`GET /v1/review/next?...`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Filters {
    pub bucket: Option<Bucket>,
    pub scene: Option<String>,
    pub camera: Option<String>,
    /// Only frames whose own time is in this range (`date_from`, `time_from`, `date_to`,
    /// `time_to`), and the zone [`Queue::dates`] reads days in; default = any time, UTC.
    pub range: TimeRange,
    /// Only frames with any of these classes ([`frame_labels`]); empty = any frame.
    pub label: BTreeSet<String>,
    pub status: StatusFilter,
    pub source: QueueSource,
    /// Only frames in this auto-label state.
    pub auto: Option<AutoFilter>,
    /// `collect.classes` and `collect.hidden_classes`, for [`AutoFilter::Overlaps`],
    /// [`AutoFilter::Both`] and [`AutoFilter::Refine`] (not from the query: the caller's config).
    /// None = every label is wanted.
    pub wanted: Option<(Vec<String>, Vec<String>)>,
    /// With [`AutoFilter::Refine`] only (`refine_kind=`): the suggestions of this kind alone count,
    /// for the filter, the order and `refine_open`. None = every kind.
    pub refine_kind: Option<RefineKind>,
    /// `balance=`: frames whose class, scene or camera has the fewest reviewed frames first
    /// ([`BalanceTally`], [`Uncertainty::balance`]); the usual order breaks ties. None = the usual
    /// order. Lists nothing more or less.
    pub balance: Option<Balance>,
    /// How the listed frames are sorted. Not from the query ([`Self::from_query`] leaves it
    /// [`Order::Uncertain`]): the Review tab's route sets it. Lists nothing more or less.
    pub order: Order,
    /// What steers [`Order::Recommended`] from outside the folder (measured recall, parked spots;
    /// [`need::Steer`]). Never from the query: the route's one snapshot per request, so the walk
    /// and the index weigh alike. None = nothing steers.
    pub steer: Option<Arc<Steer>>,
}

impl Filters {
    /// From query parameters (`bucket`, `scene`, `camera`, `label` = a comma list, any of
    /// them, empty items ignored, `status` = `unreviewed|reviewed|
    /// skipped|any`, `source` = `queue|all`, `auto` = `review|accept|nothing|none|repeats|
    /// overlaps|both|dismissed|refine`, `refine_kind` = `add|tighten|relabel|verify`, only with
    /// `auto=refine`, `balance` = a comma list of `class|scene|camera`, [`Balance::parse`],
    /// `date_from` / `date_to` = `YYYY-MM-DD` and `time_from` / `time_to` = `HH:MM`, the frames'
    /// own times kept, read in the configured zone, [`TimeRange::parse`]); empty values mean
    /// "any". Errors name the field. Never reads `order`: the order is [`Order::Uncertain`] for
    /// every caller but `GET /v1/review/next`, which sets it itself.
    pub fn from_query(q: &BTreeMap<String, String>) -> Result<Self, String> {
        Self::from_query_in(q, crate::clock::zone())
    }

    /// [`Self::from_query`] with the times read in `zone`.
    pub fn from_query_in(
        q: &BTreeMap<String, String>,
        zone: crate::clock::Zone,
    ) -> Result<Self, String> {
        let get = |k: &str| q.get(k).map(|v| v.trim()).filter(|v| !v.is_empty());
        let bucket = match get("bucket") {
            None => None,
            Some(b) => Some(Bucket::parse(b).ok_or_else(|| {
                format!(
                    "bucket: '{b}' is not one of {}",
                    Bucket::ALL.map(|b| b.as_str()).join(", ")
                )
            })?),
        };
        let scene = match get("scene") {
            None => None,
            Some(s) if layout::SCENES.contains(&s) => Some(s.to_string()),
            Some(s) => return Err(format!("scene: '{s}' is not day, night or ir")),
        };
        let status = match get("status") {
            None => StatusFilter::default(),
            Some("any") => StatusFilter::Any,
            Some(s) => StatusFilter::Is(Status::parse(s).ok_or_else(|| {
                format!("status: '{s}' is not unreviewed, reviewed, skipped or any")
            })?),
        };
        let mut label = BTreeSet::new();
        for l in get("label")
            .unwrap_or("")
            .split(',')
            .map(str::trim)
            .filter(|l| !l.is_empty())
        {
            if super::super::config::validate_classes(&[l.to_string()]).is_err() {
                return Err(format!(
                    "label: '{}' is not a valid class name (1 to {} characters, no control \
                     characters); pick a class from the list",
                    l.escape_debug(),
                    super::super::config::MAX_CLASS_LEN
                ));
            }
            label.insert(l.to_string());
        }
        let source = match get("source") {
            None | Some("queue") => QueueSource::Queue,
            Some("all") => QueueSource::All,
            Some(s) => return Err(format!("source: '{s}' is not queue or all")),
        };
        let auto = match get("auto") {
            None => None,
            Some(a) => Some(AutoFilter::parse(a).ok_or_else(|| {
                format!(
                    "auto: '{a}' is not review, accept, nothing, none, repeats, overlaps, both, \
                     dismissed or refine"
                )
            })?),
        };
        let refine_kind = match get("refine_kind") {
            None => None,
            Some(k) => {
                let kind = REFINE_KINDS
                    .iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, kind)| *kind)
                    .ok_or_else(|| {
                        format!("refine_kind: '{k}' is not add, tighten, relabel or verify")
                    })?;
                if auto != Some(AutoFilter::Refine) {
                    return Err(format!(
                        "refine_kind: '{k}' needs auto=refine (it narrows the dataset check's \
                         suggestions)"
                    ));
                }
                Some(kind)
            }
        };
        let balance = Balance::parse(get("balance").unwrap_or(""))?;
        let range = TimeRange::parse(
            get("date_from"),
            get("time_from"),
            get("date_to"),
            get("time_to"),
            zone,
        )?;
        Ok(Self {
            bucket,
            scene,
            camera: get("camera").map(str::to_string),
            range,
            label,
            status,
            source,
            auto,
            wanted: None,
            refine_kind,
            balance,
            order: Order::Uncertain,
            steer: None,
        })
    }

    /// What `balance=` balances by: [`Self::balance`] in the uncertainty order; the Recommended
    /// order weighs by recall need instead ([`Self::need`]) and the time orders by nothing.
    pub fn balance_by(&self) -> Option<Balance> {
        match self.order {
            Order::Recommended | Order::Newest | Order::Oldest => None,
            Order::Uncertain => self.balance,
        }
    }

    /// What weighs the frames under [`Order::Recommended`] ([`need::Need`]); None in the
    /// uncertainty order.
    pub(super) fn need(&self) -> Option<Need<'_>> {
        (self.order == Order::Recommended).then(|| Need::new(self.wanted(), self.steer.as_deref()))
    }

    /// [`Self::wanted`] as [`Wanted`].
    pub(super) fn wanted(&self) -> Option<Wanted<'_>> {
        self.wanted
            .as_ref()
            .map(|(classes, hidden)| Wanted { classes, hidden })
    }

    /// The wanted classes among `labels`, in the class list's spelling (aliases mapped, unwanted
    /// ones left out); every label without a class list. What [`Self::balance`] counts by.
    pub(super) fn wanted_of<'a>(
        &self,
        labels: impl IntoIterator<Item = &'a str>,
    ) -> BTreeSet<String> {
        let wanted = self.wanted();
        labels
            .into_iter()
            .filter_map(|l| match &wanted {
                Some(w) => w.class_of(l),
                None => Some(l),
            })
            .map(str::to_string)
            .collect()
    }

    /// [`Self::wanted_of`] with how sure the frame is of each wanted class (hundredths): the best
    /// of the labels that map to it.
    pub(super) fn wanted_confidence<'a>(
        &self,
        labels: impl IntoIterator<Item = (&'a str, u8)>,
    ) -> BTreeMap<String, u8> {
        let wanted = self.wanted();
        let mut of = BTreeMap::new();
        for (label, sure) in labels {
            let class = match &wanted {
                Some(w) => w.class_of(label),
                None => Some(label),
            };
            if let Some(class) = class {
                keep_best(&mut of, class, sure);
            }
        }
        of
    }

    /// Whether a frame with `labels` passes the auto filter.
    pub(super) fn auto_keeps(&self, labels: Option<&LabelFile>) -> bool {
        match self.auto {
            None => true,
            Some(AutoFilter::Overlaps) => {
                let wanted = self.wanted();
                labels.is_some_and(|l| super::stacks::needs_look(l, wanted.as_ref()))
            }
            Some(AutoFilter::Both) => {
                labels.is_some_and(|l| agreed_boxes(l, self.wanted().as_ref()) > 0)
            }
            Some(AutoFilter::Refine) => self.refine_open(labels).0 > 0,
            Some(a) => a.matches(labels),
        }
    }

    /// The live suggestions of a frame with `labels` under `auto=refine` ([`refine_open`] for
    /// [`Self::wanted`] and [`Self::refine_kind`]): how many, and the strongest one's strength;
    /// (0, 0) under any other filter (no effect on the order) and without a label file.
    pub(super) fn refine_open(&self, labels: Option<&LabelFile>) -> (u32, u32) {
        match (self.auto, labels) {
            (Some(AutoFilter::Refine), Some(l)) => {
                refine_open(l, self.wanted().as_ref(), self.refine_kind)
            }
            _ => (0, 0),
        }
    }

    /// The sort strength of a frame with `labels`: its strongest overlap suggestion under
    /// `auto=overlaps`, else 0 (no effect on the order).
    pub(super) fn overlap_strength(&self, labels: Option<&LabelFile>) -> u32 {
        match (self.auto, labels) {
            (Some(AutoFilter::Overlaps), Some(l)) => {
                super::overlaps::frame_strength(l, self.wanted().as_ref())
            }
            _ => 0,
        }
    }

    /// The sort count of a frame with `labels`: its agreed boxes under `auto=both`, else 0 (no
    /// effect on the order).
    pub(super) fn agreed_boxes(&self, labels: Option<&LabelFile>) -> u32 {
        match (self.auto, labels) {
            (Some(AutoFilter::Both), Some(l)) => {
                u32::try_from(agreed_boxes(l, self.wanted().as_ref())).unwrap_or(u32::MAX)
            }
            _ => 0,
        }
    }
}

/// The labels of the boxes of `l` that are not rejected.
pub(super) fn file_labels(l: &LabelFile) -> BTreeSet<String> {
    l.boxes
        .iter()
        .filter(|b| b.state != super::BoxState::Rejected)
        .map(|b| b.label.clone())
        .collect()
}

/// The label a model or auto-labeler proposed with `b`, when a reviewer judged it: an accepted
/// or rejected model or auto box, its `model_label` when the reviewer relabelled it to another class
/// (a truck proposal kept as a car was no truck). None for a box drawn by hand, one still pending,
/// a reject nobody judged ([`super::unjudged_reject`]: a dismissal, a bulk reject by score, a model
/// hint the page's save default rejected), an accept nobody judged (a labelers run's parked-spot
/// accept, [`super::spots::PARKED_REASON`]), a duplicate (a second box on an object says nothing
/// about the class) and an ignore region ([`super::LabelBox::is_ignore`]).
fn proposed_label(b: &super::LabelBox) -> Option<&str> {
    let decided = matches!(b.state, BoxState::Accepted | BoxState::Rejected);
    let duplicate = b.reject_reason == Some(super::RejectReason::Duplicate)
        || b.reason.as_deref() == Some(super::stacks::DUPLICATE_REASON);
    let parked =
        b.state == BoxState::Accepted && b.reason.as_deref() == Some(super::spots::PARKED_REASON);
    if b.source == super::Source::Human
        || !decided
        || duplicate
        || parked
        || b.is_ignore()
        || super::bulk::is_dismissal(b.reason.as_deref())
        || super::unjudged_reject(b)
    {
        return None;
    }
    Some(match b.model_label.as_deref() {
        Some(m) if !crate::model::coco::same_class(m, &b.label) => m,
        _ => b.label.as_str(),
    })
}

/// The labels models and auto-labelers proposed on `l` and a reviewer judged
/// ([`proposed_label`]), as written: [`Filters::wanted_of`] makes them the wanted classes
/// [`BalanceTally::precision`] counts by.
pub(super) fn proposed_labels(l: &LabelFile) -> BTreeSet<&str> {
    l.boxes.iter().filter_map(proposed_label).collect()
}

/// A score in 0..=1 as hundredths, 0..=100.
fn hundredths(score: f32) -> u8 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped to 0..=1, so 0..=100"
    )]
    let h = (score.clamp(0.0, 1.0) * 100.0).round() as u8;
    h
}

fn keep_best(of: &mut BTreeMap<String, u8>, label: &str, sure: u8) {
    let best = of.entry(label.to_string()).or_insert(0);
    *best = (*best).max(sure);
}

/// How sure the label file `l` is of each of its classes ([`file_labels`]), in hundredths: the
/// best of the boxes that are not rejected, a pending box by its score, a decided one (accepted,
/// added) or a pending one with no score counting 100.
pub(super) fn file_confidence(l: &LabelFile) -> BTreeMap<String, u8> {
    let mut of = BTreeMap::new();
    for b in l.boxes.iter().filter(|b| b.state != BoxState::Rejected) {
        let sure = match b.state {
            BoxState::Pending => b.score.map_or(100, hundredths),
            _ => 100,
        };
        keep_best(&mut of, &b.label, sure);
    }
    of
}

/// How sure the reply of `rec` is of each class of its `predictions`, in hundredths (the best
/// score of each).
pub(super) fn reply_confidence(rec: &Record) -> BTreeMap<String, u8> {
    let mut of = BTreeMap::new();
    for d in &rec.predictions {
        keep_best(&mut of, &d.label, hundredths(d.score));
    }
    of
}

/// [`frame_labels`] with how sure the frame is of each: [`file_confidence`], else
/// [`reply_confidence`]. What `balance=` weighs a class's need by.
pub(super) fn frame_confidence(rec: &Record, labels: Option<&LabelFile>) -> BTreeMap<String, u8> {
    match labels {
        Some(l) => file_confidence(l),
        None => reply_confidence(rec),
    }
}

/// The object classes of a frame: with a label file, the labels of its boxes that are not
/// rejected (accepted, added and still pending ones); without one, the labels of the reply's
/// `predictions`.
pub fn frame_labels(rec: &Record, labels: Option<&LabelFile>) -> BTreeSet<String> {
    match labels {
        Some(l) => file_labels(l),
        None => rec.predictions.iter().map(|d| d.label.clone()).collect(),
    }
}

/// A frame the queue may list, before its sidecar is read.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// `<scene>/<camera>/<date>/<stem>.jpg`.
    pub rel: String,
    pub scene: String,
    pub camera: String,
    pub buckets: Vec<Bucket>,
    /// Sent to review from the Collect tab.
    pub queued: bool,
}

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
    /// Pending boxes likely real ([`super::AutoInfo::likely`]). These frames come first, most such
    /// boxes first, so the queue opens on frames worth a look rather than on the most false boxes.
    #[serde(skip_serializing_if = "is_zero")]
    pub likely_boxes: u32,
    /// Spot edits settled every box ([`super::repeats::repeats_only`]): these frames come last.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub repeats_only: bool,
    /// `auto=overlaps` only: the strongest suggestion on the frame
    /// ([`super::overlaps::frame_strength`], 0 = none). These frames come first, strongest first.
    #[serde(skip_serializing_if = "is_zero")]
    pub overlap_strength: u32,
    /// `auto=both` only: the frame's pending boxes [`AGREED_LABELERS`] or more labelers found. These
    /// frames come first, most agreed boxes first.
    #[serde(skip_serializing_if = "is_zero")]
    pub agreed_boxes: u32,
    /// `auto=refine` only: the strongest live suggestion of the dataset check on the frame
    /// ([`super::refine::strength`], of `refine_kind` when given; 0 = none). These frames come
    /// first, strongest first.
    #[serde(skip_serializing_if = "is_zero")]
    pub refine_strength: u32,
    /// `auto=refine` only: how many suggestions of the dataset check on the frame are live (of
    /// `refine_kind` when given).
    #[serde(skip_serializing_if = "is_zero")]
    pub refine_open: u32,
    /// `balance=` only: how much the frame's class, scene and camera lack reviewed frames
    /// ([`BalanceTally::need`]). Higher scores come first, after the auto filters' own orders and
    /// before everything else but repeat-only frames, which stay last.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<BalanceNeed>,
    /// [`Order::Recommended`] only: the frame's recall need ([`need::RecallNeed`]), what the order
    /// sorts by after reopened and before repeat-only frames.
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
                    b.state == super::BoxState::Pending
                        && b.auto.triage == Some(super::Triage::Review)
                })
                .count();
            let likely = l
                .boxes
                .iter()
                .filter(|b| b.state == super::BoxState::Pending && b.auto.likely)
                .count();
            self.likely_boxes = u32::try_from(likely).unwrap_or(u32::MAX);
            self.repeats_only = super::repeats::repeats_only(l);
        }
        self
    }

    /// [`Self::margin`] in hundredths, [`u32::MAX`] without a box: what the orders sort by.
    pub(super) fn margin_hundredths(&self) -> u32 {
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
    /// (`balance=` only), then a re-label disagreement, then the most likely boxes, fewer flagged boxes (17 flagged boxes on a frame
    /// with no likely one are mostly false: an empty yard must not open the queue), then the margin
    /// in hundredths (no box last), verifier disagreement, more suppressed boxes.
    pub(super) fn key(&self) -> SortKey {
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
pub(super) type SortKey = (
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
    /// [`Order::Recommended`] only: the frame's place in its event, 0 = the first frame of the
    /// event to review ([`super::recommend`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event_rank: Option<u32>,
    /// A random pick ([`super::recommend::random_slots`]: the Review tab's default view only): a
    /// frame of the fixed pool, served in its slot whatever it shows. The page saves it with
    /// `review_pick: random` ([`super::ReviewPick`]).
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

/// Sort by [`Item::timestamp`], `newest` first ([`Order::Newest`]) or oldest first
/// ([`Order::Oldest`]), then by path either way. Nothing else counts: a time order is the
/// reviewer's choice over the uncertainty and the auto filters' orders.
pub fn sort_by_time(items: &mut [Item], newest: bool) {
    items.sort_by(|a, b| {
        let time = a.timestamp.cmp(&b.timestamp);
        if newest { time.reverse() } else { time }.then_with(|| a.frame.cmp(&b.frame))
    });
}

/// Review counts over the frames matching the filters (the status and auto filters aside).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Counts {
    pub total: u64,
    pub reviewed: u64,
    pub skipped: u64,
    /// Not reviewed or skipped yet.
    pub remaining: u64,
    pub empty_confirmed: u64,
    /// Accepted and added boxes of reviewed frames, per label.
    pub per_class: BTreeMap<String, u64>,
    /// Rejected model boxes of reviewed frames (hard-negative evidence; duplicates are not).
    pub rejected_boxes: u64,
    /// Frames with a pending box triaged `review` ([`AutoFilter::Review`]).
    pub auto_review: u64,
    /// Frames the auto-labeler's triage alone settles ([`AutoFilter::Accept`]).
    pub auto_accept: u64,
    /// Repeat-only frames ([`AutoFilter::Repeats`]).
    pub repeats_only: u64,
    /// Audit samples of the dismissal filter on reviewed frames a reviewer found real
    /// ([`super::LabelBox::audit_verdict`]).
    pub audit_accepted: u64,
    /// Audit samples on reviewed frames a reviewer found not real.
    pub audit_rejected: u64,
}

impl Counts {
    /// Add the counts of another part of the walk.
    fn merge(&mut self, other: Self) {
        let Self {
            total,
            reviewed,
            skipped,
            remaining,
            empty_confirmed,
            per_class,
            rejected_boxes,
            auto_review,
            auto_accept,
            repeats_only,
            audit_accepted,
            audit_rejected,
        } = other;
        self.total += total;
        self.reviewed += reviewed;
        self.skipped += skipped;
        self.remaining += remaining;
        self.empty_confirmed += empty_confirmed;
        for (class, n) in per_class {
            *self.per_class.entry(class).or_default() += n;
        }
        self.rejected_boxes += rejected_boxes;
        self.auto_review += auto_review;
        self.auto_accept += auto_accept;
        self.repeats_only += repeats_only;
        self.audit_accepted += audit_accepted;
        self.audit_rejected += audit_rejected;
    }

    fn add(&mut self, labels: Option<&LabelFile>) {
        self.total += 1;
        match labels.map(|l| l.status) {
            Some(Status::Reviewed) => self.reviewed += 1,
            Some(Status::Skipped) => self.skipped += 1,
            _ => self.remaining += 1,
        }
        self.auto_review += u64::from(AutoFilter::Review.matches(labels));
        self.auto_accept += u64::from(AutoFilter::Accept.matches(labels));
        self.repeats_only += u64::from(AutoFilter::Repeats.matches(labels));
        if let Some(l) = labels.filter(|l| l.status == Status::Reviewed) {
            self.empty_confirmed += u64::from(l.empty_confirmed);
            for b in l.training() {
                *self.per_class.entry(b.label.clone()).or_default() += 1;
            }
            self.rejected_boxes += l.hard_negatives().count() as u64;
            for v in l.boxes.iter().filter_map(super::LabelBox::audit_verdict) {
                if v {
                    self.audit_accepted += 1;
                } else {
                    self.audit_rejected += 1;
                }
            }
        }
    }
}

/// The sorted queue and its counts.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Queue {
    pub items: Vec<Item>,
    pub counts: Counts,
    /// Cameras among the candidates (for the filter list).
    pub cameras: Vec<String>,
    /// The first and last frame day ([`DaySpan`]: of the frames' own times, in the filter's zone)
    /// of the readable frames the source, bucket, scene and camera filters keep, before the class,
    /// time, status and auto filters (for the date inputs' bounds); None without one.
    pub dates: Option<DaySpan>,
    /// Classes ([`frame_labels`]) of the readable frames the source, bucket, scene and camera
    /// filters keep, before the class and time filters (for the filter list).
    pub labels: Vec<String>,
    /// Frames left out: unreadable sidecar or label file. Not narrowed by a time range (a frame's
    /// time is in the sidecar that does not read), but [`build`] does not read the day folders a
    /// range cannot hold ([`TimeRange::may_hold_folder`]).
    pub unreadable: u64,
    /// With [`Filters::balance`]: the reviewed frames the order weighed against.
    pub balance: Option<BalanceTally>,
    /// With [`Order::Recommended`]: the reviewed boxes the need weighed against
    /// ([`CellTally::counts`]).
    pub need: Option<NeedCounts>,
}

/// Add the frames of review lines `lines` to `out`, each once with those in `seen`.
pub(super) fn review_candidates(
    lines: Vec<ReviewLine>,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<Candidate>,
) {
    for l in lines {
        if layout::parse_rel(&l.frame).is_some() && seen.insert(l.frame.clone()) {
            out.push(Candidate {
                rel: l.frame,
                scene: l.scene,
                camera: l.camera,
                buckets: l.buckets,
                queued: true,
            });
        }
    }
}

/// Add the frames of `lines`, the index lines of a day folder of `date`, to `out`, each once with
/// those in `seen`.
pub(super) fn index_candidates(
    lines: Vec<IndexLine>,
    date: &str,
    seen: &mut BTreeSet<String>,
    out: &mut Vec<Candidate>,
) {
    for line in lines {
        let rel = line.rel(date);
        if layout::parse_rel(&rel).is_some() && seen.insert(rel.clone()) {
            out.push(Candidate {
                rel,
                scene: line.scene,
                camera: line.camera,
                buckets: line.buckets,
                queued: false,
            });
        }
    }
}

/// The candidates of `dir`: the review queue's frames first, then (with `All`) every indexed
/// frame, each once.
pub fn candidates(dir: &Path, source: QueueSource) -> Vec<Candidate> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    review_candidates(
        layout::read_review(&dir.join(REVIEW_QUEUE_FILE)),
        &mut seen,
        &mut out,
    );
    if source == QueueSource::All {
        for day in layout::day_dirs(dir) {
            let date = day
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            let lines = layout::read_index(&day.join(layout::INDEX_FILE));
            index_candidates(lines, &date, &mut seen, &mut out);
        }
    }
    out
}

/// The day folder of a frame's `rel` (from the path: a review line's own `camera` and `scene` may
/// say something else).
pub(super) fn day_of(rel: &str) -> &str {
    rel.rsplit_once('/').map_or(rel, |(day, _)| day)
}

/// `candidates` per day folder, in the order each folder first comes up.
pub(super) fn by_day(candidates: Vec<Candidate>) -> Vec<Vec<Candidate>> {
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut days: Vec<Vec<Candidate>> = Vec::new();
    for c in candidates {
        let i = *at.entry(day_of(&c.rel).to_string()).or_insert_with(|| {
            days.push(Vec::new());
            days.len() - 1
        });
        if let Some(day) = days.get_mut(i) {
            day.push(c);
        }
    }
    days
}

/// What one day folder adds to a [`Queue`].
#[derive(Default)]
struct DayQueue {
    items: Vec<Item>,
    counts: Counts,
    labels: BTreeSet<String>,
    /// The earliest and latest time of its readable frames ([`Queue::dates`]).
    span: MsSpan,
    unreadable: u64,
    /// With [`Filters::balance_by`]: the reviewed frames counted, and per item its wanted classes.
    balance: BalanceTally,
    wanted: Vec<BTreeMap<String, u8>>,
    /// [`Order::Recommended`]: every counted frame, listed ones by their index in `items`.
    members: Vec<recommend::Member>,
    /// [`Order::Recommended`]: the reviewed boxes counted, and per item what its need is made of.
    need: CellTally,
    facts: Vec<ItemFacts>,
}

/// A counted frame of a day folder for [`need::day`]: its time, whether it is an event of its own,
/// its candidates and its index among the listed items.
type Counted = (Option<i64>, bool, Vec<CellBox>, Option<usize>);

/// What the need of a listed frame is made of ([`need::Scorer::score`]).
#[derive(Debug, Default)]
struct ItemFacts {
    boxes: Vec<CellBox>,
    gaps: Vec<CellBox>,
    visit_classes: Vec<u16>,
    width: u32,
    height: u32,
    /// Its date folder.
    date: String,
    /// Its day is held out ([`Need::heldout_day`]).
    heldout: bool,
}

/// The candidates of one day folder, read: the part of [`build`] that touches files.
fn build_day(
    mut walker: Walker<'_>,
    day: &[Candidate],
    f: &Filters,
    balance: Option<Balance>,
    n: Option<&Need<'_>>,
) -> DayQueue {
    let mut q = DayQueue::default();
    let recommended = f.order == Order::Recommended;
    // [`need::day`]'s input: every counted frame (time, alone, candidates, listed index).
    let mut counted: Vec<Counted> = Vec::new();
    // Whether the day folder is held out, asked once a folder (they all come of one).
    let mut held: Option<(&str, bool)> = None;
    for c in day {
        let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
            continue;
        };
        let (Ok(rec), Ok(labels)) = (frame.record(), frame.labels()) else {
            q.unreadable += 1;
            continue;
        };
        // Its own time: the time filter's, the span's and the events'.
        let ms = recommend::event_ms(&rec.timestamp);
        DaySpan::widen(&mut q.span, ms);
        let classes = frame_labels(&rec, labels.as_ref());
        let keep = (f.label.is_empty() || f.label.iter().any(|l| classes.contains(l)))
            && f.range.keeps_ms(ms);
        let wanted = balance.map(|_| {
            let sure = frame_confidence(&rec, labels.as_ref());
            f.wanted_confidence(sure.iter().map(|(c, s)| (c.as_str(), *s)))
        });
        q.labels.extend(classes);
        if !keep {
            continue;
        }
        q.counts.add(labels.as_ref());
        if balance.is_some()
            && let Some(l) = labels.as_ref().filter(|l| l.status == Status::Reviewed)
        {
            let trained = f.wanted_of(l.training().map(|b| b.label.as_str()));
            let proposed = f.wanted_of(proposed_labels(l));
            q.balance.add(1, &c.scene, &c.camera, &trained, &proposed);
        }
        let status = labels.as_ref().map_or(Status::Unreviewed, |l| l.status);
        let listed = !matches!(f.status, StatusFilter::Is(s) if s != status)
            && f.auto_keeps(labels.as_ref());
        if recommended {
            q.members.push(recommend::Member {
                ms,
                alone: recommend::own_event(&rec),
                decided: status != Status::Unreviewed,
                listed: listed.then_some(q.items.len()),
            });
        }
        if let Some(n) = n {
            let folder = day_of(&c.rel);
            let date = need::date_of(folder);
            let heldout = match held {
                Some((d, h)) if d == folder => h,
                _ => {
                    let h = n.heldout_day(folder);
                    held = Some((folder, h));
                    h
                }
            };
            let boxes = match labels.as_ref() {
                Some(l) => need::of_file(l, n.wanted()),
                None => need::of_reply(&rec, n.wanted()),
            };
            if labels
                .as_ref()
                .is_some_and(|l| l.status == Status::Reviewed)
            {
                n.add_reviewed(
                    &mut q.need,
                    &need::Reviewed {
                        camera: &c.camera,
                        scene: &c.scene,
                        day: date,
                        width: rec.width,
                        height: rec.height,
                        boxes: &boxes,
                        heldout,
                    },
                );
            }
            if listed {
                q.facts.push(ItemFacts {
                    width: rec.width,
                    height: rec.height,
                    date: date.to_string(),
                    heldout,
                    ..ItemFacts::default()
                });
            }
            counted.push((
                ms,
                recommend::own_event(&rec),
                boxes,
                listed.then_some(q.items.len()),
            ));
        }
        if !listed {
            continue;
        }
        let (refine_open, refine_strength) = f.refine_open(labels.as_ref());
        let uncertainty = Uncertainty {
            overlap_strength: f.overlap_strength(labels.as_ref()),
            agreed_boxes: f.agreed_boxes(labels.as_ref()),
            refine_strength,
            refine_open,
            ..Uncertainty::of(&rec).with_labels(labels.as_ref())
        };
        q.items.push(Item {
            frame: c.rel.clone(),
            timestamp: rec.timestamp.clone(),
            scene: c.scene.clone(),
            camera: c.camera.clone(),
            model: rec.model.clone(),
            buckets: c.buckets.clone(),
            status,
            queued: c.queued,
            uncertainty,
            event_rank: None,
            random_pick: false,
        });
        q.wanted.extend(wanted);
    }
    if n.is_some() {
        let frames: Vec<need::DayFrame<'_>> = counted
            .iter()
            .map(|(ms, alone, boxes, _)| need::DayFrame {
                ms: *ms,
                alone: *alone,
                boxes,
            })
            .collect();
        for ((_, _, boxes, listed), out) in counted.iter().zip(need::day(&frames)) {
            if let Some(facts) = listed.and_then(|i| q.facts.get_mut(i)) {
                facts.boxes.clone_from(boxes);
                facts.gaps = out.gaps;
                facts.visit_classes = out.visit_classes;
            }
        }
    }
    q
}

/// Each item's [`Uncertainty::balance`] against `tally`; `wanted` holds the items' wanted classes
/// with how sure each frame is of them, in their order.
fn weigh(items: &mut [Item], wanted: &[BTreeMap<String, u8>], tally: &BalanceTally, by: Balance) {
    for (item, classes) in items.iter_mut().zip(wanted) {
        let class = by.class.then(|| tally.class_need(classes, &item.camera));
        item.uncertainty.balance = Some(tally.need(by, class, &item.scene, &item.camera));
    }
}

/// Each item's [`Uncertainty::need`] against `tally`; `facts` holds what each item's need is made
/// of, in their order.
fn weigh_need(items: &mut [Item], facts: &[ItemFacts], n: &Need<'_>, tally: &CellTally) {
    let scorer = Scorer::new(n, tally);
    for (item, x) in items.iter_mut().zip(facts) {
        let at = need::Facts {
            camera: &item.camera,
            scene: &item.scene,
            day: &x.date,
            width: x.width,
            height: x.height,
            heldout: x.heldout,
        };
        let d = scorer.score(&at, &x.boxes, &x.gaps);
        let visit = scorer.expands(&item.camera, &x.visit_classes);
        item.uncertainty.need = Some(scorer.explain(&d, &item.camera, &item.scene, visit));
    }
}

/// Build the queue of `dir` for `f`. Frames whose image or sidecar is gone (retention) are
/// left out silently; a sidecar or label file that does not parse counts as `unreadable`.
///
/// Under a time range, day folders that cannot hold a frame of it are not read
/// ([`TimeRange::may_hold_folder`]): the items, counts, balance and need are those of
/// [`build_every_folder`], but [`Queue::dates`], [`Queue::labels`] and [`Queue::unreadable`]
/// (gathered before the range) are of the folders read. For every caller but the Next walk:
/// bulk actions, job selections, the CLI.
pub fn build(dir: &Path, f: &Filters) -> Queue {
    build_on(dir, f, None, Folders::InRange)
}

/// [`build`] reading every day folder whatever the range, so [`Queue::dates`],
/// [`Queue::labels`] and [`Queue::unreadable`] are of every frame the other filters keep: the
/// Next walk ([`super::index::Answer::walk`]), which the review index (which counts every row)
/// must equal. Small folders, and folders past the index's ceiling.
pub fn build_every_folder(dir: &Path, f: &Filters) -> Queue {
    build_on(dir, f, None, Folders::Every)
}

/// Which day folders a walk reads under a time range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Folders {
    /// Those [`TimeRange::may_hold_folder`] keeps.
    InRange,
    /// Every one.
    Every,
}

/// How [`build_on`] arranges the Recommended order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arrangement {
    /// By recall need ([`super::need`]).
    Need,
    /// As before the need model ([`recommend::legacy`]), for the real-data comparison alone.
    #[cfg(test)]
    Legacy,
}

/// [`build`] on `threads` threads (None: as many as a walk of that size takes), reading `folders`.
fn build_on(dir: &Path, f: &Filters, threads: Option<usize>, folders: Folders) -> Queue {
    build_as(dir, f, threads, Arrangement::Need, folders)
}

/// The Recommended order of `dir` for `f` as it was before the need model: event rank as a strict
/// tier, then the balance of every dimension in bands of 250. For the real-data comparison
/// (`server::review::order_eval`) alone.
#[cfg(test)]
pub(crate) fn build_legacy(dir: &Path, f: &Filters) -> Queue {
    let f = Filters {
        order: Order::Recommended,
        ..f.clone()
    };
    build_as(dir, &f, None, Arrangement::Legacy, Folders::InRange)
}

fn build_as(
    dir: &Path,
    f: &Filters,
    threads: Option<usize>,
    how: Arrangement,
    folders: Folders,
) -> Queue {
    let legacy = how != Arrangement::Need;
    let balance = if legacy {
        Some(Balance::ALL)
    } else {
        f.balance_by()
    };
    let mut q = Queue::default();
    let mut cameras = BTreeSet::new();
    let mut kept = Vec::new();
    for c in candidates(dir, f.source) {
        cameras.insert(c.camera.clone());
        if f.scene.as_ref().is_some_and(|s| *s != c.scene)
            || f.camera.as_ref().is_some_and(|s| *s != c.camera)
            || f.bucket.is_some_and(|b| !c.buckets.contains(&b))
            || (folders == Folders::InRange
                && !f.range.may_hold_folder(need::date_of(day_of(&c.rel))))
        {
            continue;
        }
        kept.push(c);
    }
    let threads = threads.unwrap_or_else(|| parallel::walk_threads_over(kept.len()));
    let days = by_day(kept);
    let walker = Walker::new(dir);
    let n = if legacy { None } else { f.need() };
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        let day = days.get(i).map_or(&[][..], Vec::as_slice);
        build_day(walker.clone(), day, f, balance, n.as_ref())
    });
    let mut seen_labels = BTreeSet::new();
    let (mut tally, mut wanted) = (BalanceTally::default(), Vec::new());
    let (mut cells, mut facts) = (CellTally::default(), Vec::new());
    let mut events = recommend::Events::default();
    let mut span: MsSpan = None;
    for mut part in parts {
        // Each part is one day folder: its members' indices move by the items before it.
        let at = q.items.len();
        for m in &mut part.members {
            m.listed = m.listed.map(|i| i + at);
        }
        events.add_day(&mut part.members);
        q.items.extend(part.items);
        q.counts.merge(part.counts);
        seen_labels.extend(part.labels);
        span = DaySpan::merge(span, part.span);
        q.unreadable += part.unreadable;
        tally.merge(part.balance);
        wanted.extend(part.wanted);
        cells.merge(part.need);
        facts.extend(part.facts);
    }
    if let Some(by) = balance {
        weigh(&mut q.items, &wanted, &tally, by);
        q.balance = Some(tally);
    }
    if let Some(n) = &n {
        weigh_need(&mut q.items, &facts, n, &cells);
        q.need = Some(cells.counts(n.wanted().map_or(&[][..], |w| w.classes)));
    }
    match f.order {
        Order::Uncertain => sort_items(&mut q.items),
        Order::Newest => sort_by_time(&mut q.items, true),
        Order::Oldest => sort_by_time(&mut q.items, false),
        Order::Recommended => {
            // The random slots move by one with each frame decided (reviewed or skipped).
            let decided = recommend::random_slots(f)
                .then(|| q.counts.reviewed.saturating_add(q.counts.skipped));
            q.items = recommended(std::mem::take(&mut q.items), &events, decided, how);
        }
    }
    q.cameras = cameras.into_iter().collect();
    q.labels = seen_labels.into_iter().collect();
    q.dates = DaySpan::of(span, f.range.zone());
    q
}

/// `items` (weighed, [`weigh`]) in the Recommended order of `events`, each with its event rank
/// ([`recommend::arrange`]; ties as [`sort_items`]: newest, then by path). With `decided` (the
/// view has random slots, [`recommend::random_slots`]): the pool frames in their slots, marked
/// [`Item::random_pick`] ([`recommend::with_random_slots`]).
fn recommended(
    items: Vec<Item>,
    events: &recommend::Events,
    decided: Option<u64>,
    how: Arrangement,
) -> Vec<Item> {
    let visits: Vec<recommend::Visit> = items.iter().map(|i| visit_of(&i.uncertainty)).collect();
    let keys: Vec<recommend::Key> = items
        .iter()
        .zip(&visits)
        .map(|(i, v)| recommend::key(&i.uncertainty, *v))
        .collect();
    let tie = |a: usize, b: usize| match (items.get(a), items.get(b)) {
        (Some(a), Some(b)) => b
            .timestamp
            .cmp(&a.timestamp)
            .then_with(|| a.frame.cmp(&b.frame)),
        _ => a.cmp(&b),
    };
    let order = match how {
        Arrangement::Need => recommend::arrange(events, &keys, &visits, &tie),
        #[cfg(test)]
        Arrangement::Legacy => {
            let keys: Vec<recommend::legacy::Key> = items
                .iter()
                .map(|i| recommend::legacy::key(&i.uncertainty, 0))
                .collect();
            recommend::legacy::arrange(events, &keys, &tie)
        }
    };
    let served: Vec<(usize, u32, bool)> = match decided {
        Some(decided) => {
            let pool_hash_of = |i: usize| {
                let item = items.get(i)?;
                let hash = recommend::pool_hash(&item.frame);
                recommend::is_pool_frame(hash, item.uncertainty.relabel.is_some()).then_some(hash)
            };
            let path = |a: usize, b: usize| match (items.get(a), items.get(b)) {
                (Some(a), Some(b)) => a.frame.cmp(&b.frame),
                _ => a.cmp(&b),
            };
            recommend::with_random_slots(&order, &pool_hash_of, &path, decided)
        }
        None => order.into_iter().map(|(i, r)| (i, r, false)).collect(),
    };
    let mut slots: Vec<Option<Item>> = items.into_iter().map(Some).collect();
    served
        .into_iter()
        .filter_map(|(i, rank, random)| {
            let mut item = slots.get_mut(i)?.take()?;
            item.event_rank = Some(rank);
            item.random_pick = random;
            if let Some(n) = &mut item.uncertainty.need {
                n.visit_score = need::visit_score(n.score, rank, n.expanded);
            }
            Some(item)
        })
        .collect()
}

/// What the event rank divides of a frame of uncertainty `u` ([`Uncertainty::need`]; none: 0).
pub(super) fn visit_of(u: &Uncertainty) -> recommend::Visit {
    u.need
        .as_ref()
        .map_or_else(recommend::Visit::default, |n| recommend::Visit {
            score: n.score,
            expanded: n.expanded,
        })
}

/// Reviewed boxes of one class ([`Tally::coverage`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ClassCoverage {
    pub boxes: u64,
    /// scene -> boxes.
    pub by_scene: BTreeMap<String, u64>,
    /// camera -> boxes.
    pub by_camera: BTreeMap<String, u64>,
}

/// Where a folder's review stands, in one walk over its frames ([`tally`]): what the Train area's
/// status strip and the Dataset tab's coverage table show.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Tally {
    /// Every frame of the review queue and the index files that still exists.
    pub frames: u64,
    pub reviewed: u64,
    pub skipped: u64,
    /// Frames not reviewed or skipped yet.
    pub to_review: u64,
    /// Those of them in `review-queue.jsonl`, what the Review tab shows by default.
    pub queued_to_review: u64,
    /// Pending boxes on the frames to review. Boxes only a sidecar proposes (a frame with no
    /// label file) are not counted: reading every sidecar is what this walk avoids.
    pub pending_boxes: u64,
    /// Frames to review with no label file (only their sidecar's predictions): while this is above
    /// 0, `pending_boxes` undercounts the boxes to review.
    pub unfiled_to_review: u64,
    /// Of `pending_boxes`, those on frames of `review-queue.jsonl` (the Review list): what the
    /// Train area calls the boxes to review.
    pub queued_pending_boxes: u64,
    /// Of `unfiled_to_review`, frames of `review-queue.jsonl`.
    pub queued_unfiled: u64,
    /// Frames to review that no auto-label run has looked at ([`AutoFilter::Never`]).
    pub never_auto_labelled: u64,
    /// Training boxes of reviewed frames, per label as written (the export's rule: accepted and
    /// added boxes, unsure ones left out, [`super::LabelBox::is_ignore`]); a page maps the labels through
    /// the wanted classes before it shows them (aliases merged, unwanted classes out).
    pub coverage: BTreeMap<String, ClassCoverage>,
    /// Frames left out: unreadable label file.
    pub unreadable: u64,
    /// The (camera, date) of every reviewed frame, from its path (`<scene>/<camera>/<date>/...`,
    /// as the exports and the dataset check group frames): one camera's day in two scene folders
    /// is one. Sent as its count, [`Tally::reviewed_camera_days`].
    #[serde(skip)]
    pub reviewed_days: BTreeSet<(String, String)>,
}

impl ClassCoverage {
    fn merge(&mut self, other: Self) {
        let Self {
            boxes,
            by_scene,
            by_camera,
        } = other;
        self.boxes += boxes;
        for (scene, n) in by_scene {
            *self.by_scene.entry(scene).or_default() += n;
        }
        for (camera, n) in by_camera {
            *self.by_camera.entry(camera).or_default() += n;
        }
    }
}

impl Tally {
    /// Add the counts of another part of the walk.
    fn merge(&mut self, other: Self) {
        let Self {
            frames,
            reviewed,
            skipped,
            to_review,
            queued_to_review,
            pending_boxes,
            unfiled_to_review,
            queued_pending_boxes,
            queued_unfiled,
            never_auto_labelled,
            coverage,
            unreadable,
            reviewed_days,
        } = other;
        self.frames += frames;
        self.reviewed += reviewed;
        self.skipped += skipped;
        self.to_review += to_review;
        self.queued_to_review += queued_to_review;
        self.pending_boxes += pending_boxes;
        self.unfiled_to_review += unfiled_to_review;
        self.queued_pending_boxes += queued_pending_boxes;
        self.queued_unfiled += queued_unfiled;
        self.never_auto_labelled += never_auto_labelled;
        for (class, row) in coverage {
            self.coverage.entry(class).or_default().merge(row);
        }
        self.unreadable += unreadable;
        self.reviewed_days.extend(reviewed_days);
    }

    /// Distinct (camera, date) among the reviewed frames: the dataset check's groups.
    pub fn reviewed_camera_days(&self) -> u64 {
        self.reviewed_days.len() as u64
    }

    fn add(&mut self, c: &Candidate, labels: Option<&LabelFile>) {
        self.frames += 1;
        match labels.map(|l| l.status) {
            Some(Status::Reviewed) => {
                self.reviewed += 1;
                if let Some(day) = camera_day(&c.rel) {
                    self.reviewed_days.insert(day);
                }
            }
            Some(Status::Skipped) => self.skipped += 1,
            _ => {
                self.to_review += 1;
                self.queued_to_review += u64::from(c.queued);
                self.never_auto_labelled += u64::from(AutoFilter::Never.matches(labels));
                match labels {
                    Some(l) => {
                        let n = l
                            .boxes
                            .iter()
                            .filter(|b| b.state == BoxState::Pending)
                            .count() as u64;
                        self.pending_boxes += n;
                        if c.queued {
                            self.queued_pending_boxes += n;
                        }
                    }
                    None => {
                        self.unfiled_to_review += 1;
                        self.queued_unfiled += u64::from(c.queued);
                    }
                }
            }
        }
        if let Some(l) = labels.filter(|l| l.status == Status::Reviewed) {
            for b in l.training().filter(|b| !b.is_ignore()) {
                let row = self.coverage.entry(b.label.clone()).or_default();
                row.boxes += 1;
                *row.by_scene.entry(c.scene.clone()).or_default() += 1;
                *row.by_camera.entry(c.camera.clone()).or_default() += 1;
            }
        }
    }
}

/// The (camera, date) of frame `rel` (`<scene>/<camera>/<date>/<stem>.jpg`); None for another
/// shape.
fn camera_day(rel: &str) -> Option<(String, String)> {
    let mut parts = rel.split('/');
    let (_scene, camera, date, _file) =
        (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    (parts.next().is_none() && !camera.is_empty() && !date.is_empty())
        .then(|| (camera.to_string(), date.to_string()))
}

/// The parked-spot observations of the reviewed frames among `all` (the candidates of `dir`), by
/// the export's rules ([`need::spot_obs`]: the one way the review index makes them too,
/// [`super::index::reviewed_obs`]), in frame order. Reads the label file of every frame and the
/// sidecar of reviewed ones with a training box (their size).
pub fn reviewed_obs(
    dir: &Path,
    all: Vec<Candidate>,
    wanted: &Wanted<'_>,
) -> Vec<super::statics::Obs> {
    let threads = parallel::walk_threads_over(all.len());
    let days = by_day(all);
    let walker = Walker::new(dir);
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        let mut walker = walker.clone();
        let mut out = Vec::new();
        for c in days.get(i).map_or(&[][..], Vec::as_slice) {
            let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                continue;
            };
            let Ok(Some(labels)) = frame.labels() else {
                continue;
            };
            if labels.status != Status::Reviewed {
                continue;
            }
            let boxes = need::of_file(&labels, Some(wanted));
            if !boxes.iter().any(|b| b.has(need::TRAINING)) {
                continue;
            }
            let Ok(rec) = frame.record() else {
                continue;
            };
            out.push((c.rel.clone(), rec.width, rec.height, boxes));
        }
        out
    });
    let mut frames: Vec<_> = parts.into_iter().flatten().collect();
    frames.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    frames
        .iter()
        .flat_map(|(rel, w, h, boxes)| need::spot_obs(rel, *w, *h, boxes, wanted.classes))
        .collect()
}

/// The [`Tally`] of `dir`. Reads the label files, never the sidecars, so it costs about one small
/// file per frame; a caller on a request path keeps the answer ([`crate::server`]'s Train area
/// does).
pub fn tally(dir: &Path) -> Tally {
    tally_on(dir, None)
}

/// [`tally`] on `threads` threads (None: as many as a walk of that size takes).
fn tally_on(dir: &Path, threads: Option<usize>) -> Tally {
    let all = candidates(dir, QueueSource::All);
    let threads = threads.unwrap_or_else(|| parallel::walk_threads_over(all.len()));
    let days = by_day(all);
    let walker = Walker::new(dir);
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        let mut walker = walker.clone();
        let mut t = Tally::default();
        for c in days.get(i).map_or(&[][..], Vec::as_slice) {
            let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                continue;
            };
            match frame.labels() {
                Ok(labels) => t.add(c, labels.as_ref()),
                Err(_) => t.unreadable += 1,
            }
        }
        t
    });
    let mut t = Tally::default();
    for part in parts {
        t.merge(part);
    }
    t
}

/// A label file with its frame, as [`super::label_files`] lists it.
type Listed = (String, PathBuf);

/// `each` on the runs of one day folder in `files` (a list in [`super::label_files`]'s order), on
/// the threads a walk of that size takes; the results in `files`' order. For read walks only: label
/// writes stay on one thread.
pub(super) fn over_days<T: Send>(
    files: &[Listed],
    each: &(dyn Fn(&[Listed]) -> Vec<T> + Sync),
) -> Vec<T> {
    over_days_on(files, parallel::walk_threads_over(files.len()), each)
}

fn over_days_on<T: Send>(
    files: &[Listed],
    threads: usize,
    each: &(dyn Fn(&[Listed]) -> Vec<T> + Sync),
) -> Vec<T> {
    let days: Vec<&[Listed]> = files
        .chunk_by(|a, b| day_of(&a.0) == day_of(&b.0))
        .collect();
    let parts = parallel::map_all_at(days.len(), threads, parallel::Spawned::Background, &|i| {
        days.get(i).map_or_else(Vec::new, |day| each(day))
    });
    parts.into_iter().flatten().collect()
}

/// Whether [`labelled`] goes on to read the file of `rel`: what its name alone says.
fn name_passes(rel: &str, f: &Filters, keep: &dyn Fn(&str) -> bool) -> bool {
    layout::parse_rel(rel).is_some_and(|r| {
        keep(rel)
            && !f.scene.as_ref().is_some_and(|s| *s != r.scene)
            && !f.camera.as_ref().is_some_and(|c| *c != r.camera)
            && f.range.may_hold_folder(&r.date)
    })
}

/// The label file at `path` of frame `rel`, when the frame's files and the bucket, time and class
/// filters of `f` let it through.
fn read_passing(walker: &mut Walker<'_>, f: &Filters, rel: &str, path: &Path) -> Option<LabelFile> {
    let frame = Frame::resolve_in(walker, rel)?;
    // The buckets a review line or an index line carries and the frame's time: the sidecar's.
    if f.bucket.is_some() || !f.range.is_any() {
        let rec = frame.record().ok()?;
        if f.bucket.is_some_and(|b| !rec.buckets.contains(&b)) || !f.range.keeps(&rec.timestamp) {
            return None;
        }
    }
    let l = super::read(path).ok().flatten()?;
    if !f.label.is_empty() {
        let classes = file_labels(&l);
        if !f.label.iter().any(|c| classes.contains(c)) {
            return None;
        }
    }
    Some(l)
}

/// The label files of `dir` ([`super::label_files`], in its order) that the bucket, scene, camera,
/// time and class filters of `f` and `keep` select, read one at a time, so a caller may write between
/// them. For edits of already labelled frames, reviewed ones too: [`build`] only reaches what
/// `f.source` draws from (by default `review-queue.jsonl`, which a frame reviewed under "all
/// collected" is not in), so `source` is not used here, nor are `status` and `auto`. A frame whose
/// image, sidecar or label file does not read is left out.
pub fn labelled<'a>(
    dir: &'a Path,
    f: &'a Filters,
    keep: &'a dyn Fn(&str) -> bool,
) -> impl Iterator<Item = (String, LabelFile)> + 'a {
    let mut walker = Walker::new(dir);
    super::label_files(dir)
        .into_iter()
        .filter_map(move |(rel, path)| {
            if !name_passes(&rel, f, keep) {
                return None;
            }
            let l = read_passing(&mut walker, f, &rel, &path)?;
            Some((rel, l))
        })
}

/// What `each` makes of the files [`labelled`] selects, in the same order, on the threads a walk
/// of that size takes: for a walk that only reads and acts afterwards. `keep` runs on this thread.
pub fn labelled_map<T: Send>(
    dir: &Path,
    f: &Filters,
    keep: &dyn Fn(&str) -> bool,
    each: &(dyn Fn(&str, LabelFile) -> Option<T> + Sync),
) -> Vec<T> {
    let mut files = super::label_files(dir);
    files.retain(|(rel, _)| name_passes(rel, f, keep));
    let walker = Walker::new(dir);
    over_days(&files, &|day| {
        let mut walker = walker.clone();
        day.iter()
            .filter_map(|(rel, path)| each(rel, read_passing(&mut walker, f, rel, path)?))
            .collect()
    })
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
