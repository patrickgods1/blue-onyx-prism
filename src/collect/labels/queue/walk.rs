//! The walk that builds the queue: the frames it may list ([`candidates`]), read a day folder at a
//! time, filtered, weighed and sorted into a [`Queue`] with its [`Counts`] ([`build`]), or handed to a
//! caller frame by frame as they are read ([`listed_map`]).

use super::super::super::layout::{self, REVIEW_QUEUE_FILE, ReviewLine, Walker};
use super::super::super::record::{Bucket, IndexLine, Record};
use super::super::need::{self, CellBox, CellTally, Need, NeedCounts, Scorer};
use super::super::recommend;
use super::super::{Frame, LabelFile, Status};
use super::balance::{Balance, BalanceTally};
use super::filters::{AutoFilter, Filters, Order, QueueSource, StatusFilter};
use super::frame_classes::{frame_confidence, frame_labels, proposed_labels};
use super::range::{DaySpan, MsSpan};
use super::rank::{Item, Uncertainty, sort_by_time, sort_items};
use crate::parallel;
use crate::sync::LockExt as _;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::Mutex;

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
    /// ([`super::super::LabelBox::audit_verdict`]).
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

    pub(super) fn add(&mut self, labels: Option<&LabelFile>) {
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
            for v in l
                .boxes
                .iter()
                .filter_map(super::super::LabelBox::audit_verdict)
            {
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
    /// Frames left out: unreadable sidecar or label file; and 1 for each file or folder that could
    /// not be read and may list more ([`candidates_checked`]). Not narrowed by a time range (a
    /// frame's time is in the sidecar that does not read), but [`build`] does not read the day
    /// folders a range cannot hold ([`super::TimeRange::may_hold_folder`]).
    pub unreadable: u64,
    /// With [`Filters::balance`]: the reviewed frames the order weighed against.
    pub balance: Option<BalanceTally>,
    /// With [`Order::Recommended`]: the reviewed boxes the need weighed against
    /// ([`CellTally::counts`]).
    pub need: Option<NeedCounts>,
}

/// Add the frames of review lines `lines` to `out`, each once with those in `seen`.
pub(in crate::collect::labels) fn review_candidates(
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
pub(in crate::collect::labels) fn index_candidates(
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
/// frame, each once. Frames of a file or folder that could not be read are left out without a word but
/// the log's: a caller with a place to say so asks [`candidates_checked`].
pub fn candidates(dir: &Path, source: QueueSource) -> Vec<Candidate> {
    candidates_checked(dir, source).0
}

/// [`candidates`], and what could not be read and may list more of them: the review queue, and (with
/// `All`) index files and the scene and camera folders they are in, each with the reason. A `dir` that
/// is not there is an empty dataset ([`layout::day_dirs_checked`]).
pub fn candidates_checked(dir: &Path, source: QueueSource) -> (Vec<Candidate>, Vec<String>) {
    if crate::collect::config::nothing_at(dir) {
        return (Vec::new(), Vec::new());
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut unread = Vec::new();
    let queue = layout::queue_lines(&dir.join(REVIEW_QUEUE_FILE));
    unread.extend(queue.failed);
    review_candidates(queue.lines, &mut seen, &mut out);
    if source == QueueSource::All {
        let (days, unlisted) = layout::day_dirs_checked(dir);
        unread.extend(
            unlisted
                .iter()
                .map(|p| format!("{}: the folder could not be listed", p.display())),
        );
        for day in days {
            let date = day
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string();
            let index = layout::index_lines(&day.join(layout::INDEX_FILE));
            unread.extend(index.failed);
            index_candidates(index.lines, &date, &mut seen, &mut out);
        }
    }
    (out, unread)
}

/// The day folder of a frame's `rel` (from the path: a review line's own `camera` and `scene` may
/// say something else).
pub(in crate::collect::labels) fn day_of(rel: &str) -> &str {
    rel.rsplit_once('/').map_or(rel, |(day, _)| day)
}

/// `candidates` per day folder, in the order each folder first comes up.
pub(in crate::collect::labels) fn by_day(candidates: Vec<Candidate>) -> Vec<Vec<Candidate>> {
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

/// What a walk shows of each frame it lists, on the thread that read it: its path, sidecar and
/// label file (None: it has none).
type Seen<'a> = &'a (dyn Fn(&str, &Record, Option<&LabelFile>) + Sync);

/// The candidates of one day folder, read: the part of [`build`] that touches files.
fn build_day(
    mut walker: Walker<'_>,
    day: &[Candidate],
    f: &Filters,
    balance: Option<Balance>,
    n: Option<&Need<'_>>,
    seen: Seen<'_>,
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
        seen(&c.rel, &rec, labels.as_ref());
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
/// left out silently; a sidecar or label file that does not parse counts as `unreadable`, as does a
/// review queue or index that cannot be read ([`Queue::unreadable`]).
///
/// Under a time range, day folders that cannot hold a frame of it are not read
/// ([`super::TimeRange::may_hold_folder`]): the items, counts, balance and need are those of
/// [`build_every_folder`], but [`Queue::dates`], [`Queue::labels`] and [`Queue::unreadable`]
/// (gathered before the range) are of the folders read. For every caller but the Next walk:
/// job selections, the CLI and, through [`listed_map`], the bulk actions.
pub fn build(dir: &Path, f: &Filters) -> Queue {
    build_on(dir, f, None, Folders::InRange)
}

/// [`build`] reading every day folder whatever the range, so [`Queue::dates`],
/// [`Queue::labels`] and [`Queue::unreadable`] are of every frame the other filters keep: the
/// Next walk ([`super::super::index::Answer::walk`]), which the review index (which counts every row)
/// must equal. Small folders, and folders past the index's ceiling.
pub fn build_every_folder(dir: &Path, f: &Filters) -> Queue {
    build_on(dir, f, None, Folders::Every)
}

/// What `each` makes of the sidecar and label file (None: it has none) of the frames [`build`]
/// lists for `f`, in its order: for an action that first looks, then edits. Every file is read once,
/// and `each` runs on the walk's threads, so it only reads. The order is known when the last folder
/// is read, so a limit goes on the answer.
pub(in crate::collect::labels) fn listed_map<T: Send>(
    dir: &Path,
    f: &Filters,
    each: &(dyn Fn(&Record, Option<&LabelFile>) -> Option<T> + Sync),
) -> Vec<(String, T)> {
    listed_map_on(dir, f, None, each)
}

/// [`listed_map`] on `threads` threads ([`build_on`]).
pub(super) fn listed_map_on<T: Send>(
    dir: &Path,
    f: &Filters,
    threads: Option<usize>,
    each: &(dyn Fn(&Record, Option<&LabelFile>) -> Option<T> + Sync),
) -> Vec<(String, T)> {
    let made = Mutex::new(HashMap::new());
    let q = build_as(
        dir,
        f,
        threads,
        Arrangement::Need,
        Folders::InRange,
        &|rel, rec, labels| {
            if let Some(t) = each(rec, labels) {
                made.lock_recover().insert(rel.to_string(), t);
            }
        },
    );
    let mut made = std::mem::take(&mut *made.lock_recover());
    q.items
        .into_iter()
        .filter_map(|i| made.remove(&i.frame).map(|t| (i.frame, t)))
        .collect()
}

/// Which day folders a walk reads under a time range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Folders {
    /// Those [`super::TimeRange::may_hold_folder`] keeps.
    InRange,
    /// Every one.
    Every,
}

/// How [`build_on`] arranges the Recommended order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arrangement {
    /// By recall need ([`super::super::need`]).
    Need,
    /// As before the need model ([`recommend::legacy`]), for the real-data comparison alone.
    #[cfg(test)]
    Legacy,
}

/// [`build`] on `threads` threads (None: as many as a walk of that size takes), reading `folders`.
pub(super) fn build_on(dir: &Path, f: &Filters, threads: Option<usize>, folders: Folders) -> Queue {
    build_as(dir, f, threads, Arrangement::Need, folders, &|_, _, _| {})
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
    build_as(
        dir,
        &f,
        None,
        Arrangement::Legacy,
        Folders::InRange,
        &|_, _, _| {},
    )
}

fn build_as(
    dir: &Path,
    f: &Filters,
    threads: Option<usize>,
    how: Arrangement,
    folders: Folders,
    seen: Seen<'_>,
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
    let (all, unread) = candidates_checked(dir, f.source);
    q.unreadable = unread.len() as u64;
    for c in all {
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
        build_day(walker.clone(), day, f, balance, n.as_ref(), seen)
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
fn visit_of(u: &Uncertainty) -> recommend::Visit {
    u.need
        .as_ref()
        .map_or_else(recommend::Visit::default, |n| recommend::Visit {
            score: n.score,
            expanded: n.expanded,
        })
}
