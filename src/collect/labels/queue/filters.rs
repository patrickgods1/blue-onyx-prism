//! What a caller asks the queue for: [`Filters`] with its parts ([`QueueSource`], [`StatusFilter`],
//! [`AutoFilter`], [`Order`]), how they are read from a query, and which label files the auto
//! filters keep.

use super::super::super::layout;
use super::super::super::record::Bucket;
use super::super::bulk::Wanted;
use super::super::need::{Need, Steer};
use super::super::refine::Kind as RefineKind;
use super::super::{BoxState, LabelFile, Status, Triage};
use super::balance::Balance;
use super::frame_classes::keep_best;
use super::range::TimeRange;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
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
    /// The triage alone settles the frame ([`super::super::auto_accept_eligible`]).
    Accept,
    /// Auto-labelled ([`LabelFile::auto_run`]) and no box carries auto evidence: the run found
    /// nothing of the classes it looked for ([`super::super::AutoRun::classes`]; empty = the whole
    /// class list of the time), which says nothing about the other classes.
    Nothing,
    /// Never auto-labelled: no `auto_run` and no box with auto evidence (frames without a label
    /// file too).
    #[serde(rename = "none")]
    Never,
    /// Repeat-only: spot edits settled every box ([`super::super::repeats::repeats_only`]).
    Repeats,
    /// Stacked or overlapping boxes no reviewer has looked at
    /// ([`super::super::stacks::needs_look`]), any review status. With a class list
    /// ([`Filters::wanted`]) rejected and unwanted boxes do not count; [`AutoFilter::matches`] has
    /// none, so there every label counts. A frame without a label file is not listed: it is
    /// pre-filled, and a save rejects its pending duplicates.
    Overlaps,
    /// A pending box with [`AGREED_LABELERS`] or more `labelers` ([`agreed_boxes`]): likely real
    /// and still unsettled, so a decided box never counts. With a class list ([`Filters::wanted`])
    /// boxes of unwanted classes do not count either; [`AutoFilter::matches`] has none, so there
    /// every label counts.
    Both,
    /// At least one box a labelers run or the size floor rule dismissed
    /// ([`super::super::LabelBox::is_dismissed`]), pending boxes or not: a frame left with only
    /// such boxes has nothing else to find it by.
    Dismissed,
    /// A suggestion of the dataset check a reviewer can act on ([`super::super::refine::live`]),
    /// any review status; of [`Filters::refine_kind`] only when that is set. Strongest first
    /// ([`super::super::refine::frame_strength`], item fields `refine_strength` and `refine_open`).
    /// With a class list ([`Filters::wanted`]) classes are spelled and filtered through it, as the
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
            AutoFilter::Accept => labels.is_some_and(super::super::auto_accept_eligible),
            AutoFilter::Nothing => ran && !evidence,
            AutoFilter::Never => !ran && !evidence,
            AutoFilter::Repeats => labels.is_some_and(super::super::repeats::repeats_only),
            AutoFilter::Overlaps => {
                labels.is_some_and(|l| super::super::stacks::needs_look(l, None))
            }
            AutoFilter::Both => labels.is_some_and(|l| agreed_boxes(l, None) > 0),
            AutoFilter::Dismissed => {
                labels.is_some_and(|l| l.boxes.iter().any(super::super::LabelBox::is_dismissed))
            }
            AutoFilter::Refine => labels.is_some_and(|l| refine_open(l, None, None).0 > 0),
        }
    }
}

/// The kinds `refine_kind=` names ([`Filters::refine_kind`]): every kind a check writes and a
/// reviewer can act on.
pub(super) const REFINE_KINDS: [(&str, RefineKind); 4] = [
    ("add", RefineKind::Add),
    ("tighten", RefineKind::Tighten),
    ("relabel", RefineKind::Relabel),
    ("verify", RefineKind::Verify),
];

/// The live suggestions of `l` ([`super::super::refine::live`], with `wanted` when given), of
/// `kind` only when given: how many, and the strongest one's [`super::super::refine::strength`] (0
/// for none).
fn refine_open(l: &LabelFile, wanted: Option<&Wanted<'_>>, kind: Option<RefineKind>) -> (u32, u32) {
    super::super::refine::live(l, wanted)
        .iter()
        .filter(|x| kind.is_none_or(|k| x.suggestion.kind == k))
        .fold((0u32, 0u32), |(n, top), x| {
            (
                n.saturating_add(1),
                top.max(super::super::refine::strength(x.suggestion)),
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

/// How the queue sorts what it lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Order {
    /// Most uncertain first ([`super::Uncertainty::key`], [`super::sort_items`]), after the auto
    /// filters' own orders and `balance=`: what bulk actions, auto-label runs, previews and the CLI
    /// take.
    #[default]
    Uncertain,
    /// The recall need ([`super::super::need`]) divided by the event rank, in bands, then the
    /// uncertainty ([`super::super::recommend`]). Only `GET /v1/review/next` asks for it, without
    /// `auto=` and `balance=`; [`Filters::from_query`] never does.
    Recommended,
    /// Newest first: [`super::Item::timestamp`] descending, then the path
    /// ([`super::sort_by_time`]). Only `GET /v1/review/next` asks for it (`order=newest`, never
    /// with `balance=`); an `auto=` filter still narrows the list but its own order gives way.
    Newest,
    /// Oldest first: [`super::Item::timestamp`] ascending, then the path ([`super::sort_by_time`]);
    /// as [`Self::Newest`] otherwise.
    Oldest,
}

/// Queue filters (`GET /v1/review/next?...`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Filters {
    pub bucket: Option<Bucket>,
    pub scene: Option<String>,
    pub camera: Option<String>,
    /// Only frames whose own time is in this range (`date_from`, `time_from`, `date_to`,
    /// `time_to`), and the zone [`super::Queue::dates`] reads days in; default = any time, UTC.
    pub range: TimeRange,
    /// Only frames with any of these classes ([`super::frame_labels`]); empty = any frame.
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
    /// ([`super::BalanceTally`], [`super::Uncertainty::balance`]); the usual order breaks ties.
    /// None = the usual order. Lists nothing more or less.
    pub balance: Option<Balance>,
    /// How the listed frames are sorted. Not from the query ([`Self::from_query`] leaves it
    /// [`Order::Uncertain`]): the Review tab's route sets it. Lists nothing more or less.
    pub order: Order,
    /// What steers [`Order::Recommended`] from outside the folder (measured recall, parked spots;
    /// [`super::super::need::Steer`]). Never from the query: the route's one snapshot per request,
    /// so the walk and the index weigh alike. None = nothing steers.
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
            if super::super::super::config::validate_classes(&[l.to_string()]).is_err() {
                return Err(format!(
                    "label: '{}' is not a valid class name (1 to {} characters, no control \
                     characters); pick a class from the list",
                    l.escape_debug(),
                    super::super::super::config::MAX_CLASS_LEN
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

    /// What weighs the frames under [`Order::Recommended`] ([`super::super::need::Need`]); None in
    /// the uncertainty order.
    pub(in crate::collect::labels) fn need(&self) -> Option<Need<'_>> {
        (self.order == Order::Recommended).then(|| Need::new(self.wanted(), self.steer.as_deref()))
    }

    /// [`Self::wanted`] as [`Wanted`].
    pub(in crate::collect::labels) fn wanted(&self) -> Option<Wanted<'_>> {
        self.wanted
            .as_ref()
            .map(|(classes, hidden)| Wanted { classes, hidden })
    }

    /// The wanted classes among `labels`, in the class list's spelling (aliases mapped, unwanted
    /// ones left out); every label without a class list. What [`Self::balance`] counts by.
    pub(in crate::collect::labels) fn wanted_of<'a>(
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
    pub(in crate::collect::labels) fn wanted_confidence<'a>(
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
    pub(in crate::collect::labels) fn auto_keeps(&self, labels: Option<&LabelFile>) -> bool {
        match self.auto {
            None => true,
            Some(AutoFilter::Overlaps) => {
                let wanted = self.wanted();
                labels.is_some_and(|l| super::super::stacks::needs_look(l, wanted.as_ref()))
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
    pub(in crate::collect::labels) fn refine_open(&self, labels: Option<&LabelFile>) -> (u32, u32) {
        match (self.auto, labels) {
            (Some(AutoFilter::Refine), Some(l)) => {
                refine_open(l, self.wanted().as_ref(), self.refine_kind)
            }
            _ => (0, 0),
        }
    }

    /// The sort strength of a frame with `labels`: its strongest overlap suggestion under
    /// `auto=overlaps`, else 0 (no effect on the order).
    pub(in crate::collect::labels) fn overlap_strength(&self, labels: Option<&LabelFile>) -> u32 {
        match (self.auto, labels) {
            (Some(AutoFilter::Overlaps), Some(l)) => {
                super::super::overlaps::frame_strength(l, self.wanted().as_ref())
            }
            _ => 0,
        }
    }

    /// The sort count of a frame with `labels`: its agreed boxes under `auto=both`, else 0 (no
    /// effect on the order).
    pub(in crate::collect::labels) fn agreed_boxes(&self, labels: Option<&LabelFile>) -> u32 {
        match (self.auto, labels) {
            (Some(AutoFilter::Both), Some(l)) => {
                u32::try_from(agreed_boxes(l, self.wanted().as_ref())).unwrap_or(u32::MAX)
            }
            _ => 0,
        }
    }
}
