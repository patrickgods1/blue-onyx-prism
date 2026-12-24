//! Repeat detections of fixed cameras: the same false positive (a railing, a plant) or the same
//! parked car at one spot, frame after frame. Pure parts: which boxes a spot matches
//! ([`Spot::matches`]: a pending model / auto box of the same object class, [`same_object`], at
//! IoU >= [`Spot::min_iou`]) and whether a frame holds only such decided repeats
//! ([`repeats_only`]). IO: the per-camera history of the reviewer's decisions ([`history`], the
//! Review tab's "rejected here before" hint; cached per folder and camera, [`invalidate`] after
//! every write of the folder's label files). The bulk edits are [`super::bulk::bulk_spot`] and
//! [`super::bulk::bulk_accept_repeats`]; what a labelers run does with spots is in [`super::spots`].

use super::super::layout::Walker;
use super::{BoxState, LabelBox, LabelFile, RejectReason, Source, Status};
use crate::sync::LockExt;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// IoU at or above which "reject this spot everywhere" takes a box.
pub const REJECT_SPOT_IOU: f32 = 0.6;
/// IoU at or above which "accept this spot everywhere" takes a box (stricter: accepting a
/// different object is worse than leaving it pending).
pub const ACCEPT_SPOT_IOU: f32 = 0.8;
/// The provenance (`reason`) a spot edit gives a box that had none.
pub const REPEAT_SPOT_REASON: &str = "repeat_spot";
/// Most boxes [`history`] returns per camera (newest frames first).
pub const HISTORY_CAP: usize = 2000;
/// Earlier decisions at a place that make it a spot (the Review tab's `REPEAT_MIN`).
pub const REPEAT_MIN: usize = 2;
/// How long a cached history is used without a write of the folder (label files written by
/// other processes, such as an auto-label run, show up after this).
pub const HISTORY_TTL: Duration = Duration::from_secs(60);

/// Vehicle classes: a box of one may stand for an object another names (the Review tab's
/// `VEHICLES`, `assets/review-rules.js`).
pub const VEHICLES: [&str; 4] = ["car", "truck", "bus", "van"];

/// Two labels that can name one object: the same class, or two vehicle classes.
pub fn same_object(a: &str, b: &str) -> bool {
    a == b || (VEHICLES.contains(&a) && VEHICLES.contains(&b))
}

/// What a spot edit does to the boxes it matches.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// Rejected, with the reviewer's reason if any.
    Reject(Option<RejectReason>),
    /// Accepted (the same label only, at [`ACCEPT_SPOT_IOU`]).
    Accept,
}

/// A box of one camera's frames to find again on its other frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Spot {
    pub camera: String,
    pub label: String,
    /// `[x0, y0, x1, y1]` in pixels of a `width` x `height` frame.
    pub bbox: [f32; 4],
    pub width: u32,
    pub height: u32,
    pub min_iou: f32,
}

impl Spot {
    /// Whether `b` is a box this spot takes for `verdict`: a pending model or auto box at IoU >=
    /// `min_iou`, of the same object class (a reject) or the same label (an accept).
    pub fn matches(&self, b: &LabelBox, verdict: &Verdict) -> bool {
        let label_ok = match verdict {
            Verdict::Reject(_) => same_object(&b.label, &self.label),
            Verdict::Accept => b.label == self.label,
        };
        b.source != Source::Human
            && b.state == BoxState::Pending
            && label_ok
            && super::iou(&b.bbox, &self.bbox) >= self.min_iou
    }

    /// Boxes of `f` [`Self::matches`] takes; only on an unreviewed frame.
    pub fn count(&self, f: &LabelFile, verdict: &Verdict) -> usize {
        if f.status != Status::Unreviewed {
            return 0;
        }
        f.boxes.iter().filter(|b| self.matches(b, verdict)).count()
    }

    /// Apply `verdict` to the boxes of `f` [`Self::matches`] takes, mark the frame
    /// ([`LabelFile::repeat_spot`]) and return how many; only on an unreviewed frame. A box keeps
    /// its own provenance (`reason`) and gets [`REPEAT_SPOT_REASON`] when it had none.
    pub fn apply(&self, f: &mut LabelFile, verdict: &Verdict) -> usize {
        if f.status != Status::Unreviewed {
            return 0;
        }
        let mut n = 0;
        for b in f.boxes.iter_mut().filter(|b| self.matches(b, verdict)) {
            match verdict {
                Verdict::Reject(why) => {
                    b.state = BoxState::Rejected;
                    b.difficult = false;
                    b.reject_reason = why.clone();
                }
                Verdict::Accept => {
                    b.state = BoxState::Accepted;
                    // The look that flag remembers did not cover this box.
                    f.checked_before_reopen = false;
                }
            }
            if b.reason.is_none() {
                b.reason = Some(REPEAT_SPOT_REASON.into());
            }
            n += 1;
        }
        if n > 0 {
            f.repeat_spot = true;
        }
        n
    }
}

/// A frame whose boxes a spot edit settled: unreviewed, touched by a spot edit
/// ([`LabelFile::repeat_spot`]), no pending box left, no dismissed box
/// ([`LabelBox::is_dismissed`]: a save claims the frame is complete, and nobody saw those), and no
/// accepted box the VLM said no to (a spot edit or a parked spot took it, nobody looked at this
/// frame, and the parked car may have left: [`super::spots`]'s rule, also for the page's "accept
/// this spot"). Sorted last in the queue; the "accept repeat-only frames" bulk save takes these
/// only.
pub fn repeats_only(f: &LabelFile) -> bool {
    f.status == Status::Unreviewed
        && f.repeat_spot
        && !f.boxes.iter().any(|b| {
            b.state == BoxState::Pending
                || b.is_dismissed()
                || (b.state == BoxState::Accepted
                    && b.auto.vlm.as_ref().is_some_and(super::VlmCheck::says_no))
        })
}

/// One earlier decision at a camera ([`history`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Decision {
    /// The frame (`<scene>/<camera>/<date>/<stem>.jpg`): the page leaves out the frame it shows.
    pub frame: String,
    pub label: String,
    pub bbox: [f32; 4],
    /// `accepted` or `rejected`.
    pub state: BoxState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reject_reason: Option<RejectReason>,
    pub width: u32,
    pub height: u32,
}

/// The reviewer's decisions on one camera's frames ([`history`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct History {
    pub camera: String,
    pub decisions: Vec<Decision>,
    /// More decisions than [`HISTORY_CAP`] (the oldest frames are left out).
    pub truncated: bool,
}

/// Whether a decided box counts as the reviewer's own look at that spot: a model or auto box
/// accepted or rejected, not by a rule over many frames (the low-score and unwanted-class
/// rejects, a labelers run's dismissals, its parked accepts, an earlier spot edit; counting those
/// would make a spot look more certain than any look at it was). A duplicate reject is no verdict on the spot either: another box stays on the
/// object there (a real parked car must not read "rejected here N times"), and neither is a
/// too-small reject: a real object, only too small to label. Twin of the page's `lookedAt`.
fn counts(b: &LabelBox) -> bool {
    b.source != Source::Human
        && matches!(b.state, BoxState::Accepted | BoxState::Rejected)
        && !matches!(
            b.reject_reason,
            Some(RejectReason::Duplicate | RejectReason::TooSmall)
        )
        && !super::bulk::is_dismissal(b.reason.as_deref())
        && !matches!(
            b.reason.as_deref(),
            Some(
                super::bulk::LOW_SCORE_REASON
                    | super::bulk::OTHER_CLASS_REASON
                    | REPEAT_SPOT_REASON
                    | super::spots::PARKED_REASON
            )
        )
}

/// Scan `dir` for the decisions of `camera` ([`counts`]), newest frames first, at most `cap`.
/// A frame whose sidecar does not read (its size is unknown) is left out.
pub fn scan(dir: &Path, camera: &str, cap: usize) -> History {
    let mut files = super::camera_label_files(dir, camera);
    // `<scene>/<camera>/<date>/<stem>`: newest date first, then the newest stem (a UTC time).
    files.sort_by(|a, b| {
        let key = |r: &str| {
            let mut p = r.split('/').skip(2);
            (
                p.next().unwrap_or("").to_string(),
                p.next().unwrap_or("").to_string(),
            )
        };
        key(&b.0).cmp(&key(&a.0))
    });
    let mut h = History {
        camera: camera.to_string(),
        ..History::default()
    };
    let mut walker = Walker::new(dir);
    'files: for (rel, path) in files {
        let Some(l) = super::read(&path).ok().flatten() else {
            continue;
        };
        if !l.boxes.iter().any(counts) {
            continue;
        }
        let Some(rec) = super::Frame::resolve_in(&mut walker, &rel).and_then(|f| f.record().ok())
        else {
            continue;
        };
        for b in l.boxes.iter().filter(|b| counts(b)) {
            if h.decisions.len() >= cap {
                h.truncated = true;
                break 'files;
            }
            h.decisions.push(Decision {
                frame: rel.clone(),
                label: b.label.clone(),
                bbox: b.bbox,
                state: b.state,
                reject_reason: b.reject_reason.clone(),
                width: rec.width,
                height: rec.height,
            });
        }
    }
    h
}

/// The canonical folder and the camera of a history.
type Key = (PathBuf, String);
type Cache = HashMap<Key, (Instant, Arc<History>)>;

fn cache() -> &'static Mutex<Cache> {
    static CACHE: std::sync::OnceLock<Mutex<Cache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Scans running ([`history`]): per scan id, its folder and whether a label file under it was
/// written meanwhile (then the scan is not cached).
fn scanning() -> &'static Mutex<HashMap<u64, (PathBuf, bool)>> {
    static SCANNING: std::sync::OnceLock<Mutex<HashMap<u64, (PathBuf, bool)>>> =
        std::sync::OnceLock::new();
    SCANNING.get_or_init(|| Mutex::new(HashMap::new()))
}

/// One running scan and those waiting for it ([`history_with`]).
#[derive(Default)]
struct Flight {
    /// `None` while it runs; then its history, `None` inside when the scan panicked.
    done: Mutex<Option<Option<Arc<History>>>>,
    finished: Condvar,
}

impl Flight {
    /// Wait for the scan; its history, unless it panicked.
    fn wait(&self) -> Option<Arc<History>> {
        let mut done = self.done.lock_recover();
        loop {
            if let Some(h) = done.as_ref() {
                return h.clone();
            }
            done = self.finished.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The running scan of each folder and camera.
fn flights() -> &'static Mutex<HashMap<Key, Arc<Flight>>> {
    static FLIGHTS: std::sync::OnceLock<Mutex<HashMap<Key, Arc<Flight>>>> =
        std::sync::OnceLock::new();
    FLIGHTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Ends a scan when dropped, panic included, so one failure wedges neither the waiters nor the
/// next [`written`].
struct Landing {
    id: u64,
    key: Key,
    flight: Arc<Flight>,
    history: Option<Arc<History>>,
}

impl Drop for Landing {
    fn drop(&mut self) {
        scanning().lock_recover().remove(&self.id);
        // In this order: a caller that finds no flight finds the cache already filled.
        flights().lock_recover().remove(&self.key);
        *self.flight.done.lock_recover() = Some(self.history.take());
        self.flight.finished.notify_all();
    }
}

/// [`scan`] of `camera` under `dir`, cached until a label file under `dir` is written
/// ([`written`], [`invalidate`]) or for [`HISTORY_TTL`] (writes by other processes). One scan per
/// folder and camera at a time: a second caller waits for the running one.
pub fn history(dir: &Path, camera: &str) -> Arc<History> {
    // Keyed by the canonical folder: the frames' paths ([`super::Frame::resolve`]) are canonical.
    let root = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    history_with((root, camera.to_string()), &|| {
        scan(dir, camera, HISTORY_CAP)
    })
}

/// The cached history of `key`, else `scan`'s, one scan at a time.
///
/// A waiter whose scan was overtaken by a write ([`written`], not cached) may have been handed
/// something older than what it came for, so it asks again; the scan it then meets started after
/// it arrived, which is as good as its own, so it takes that answer whatever happens to it: under
/// a steady stream of writes the waiters do not run one scan each, one after the other.
fn history_with(key: Key, scan: &dyn Fn() -> History) -> Arc<History> {
    static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut started_since_arrival = false;
    loop {
        if let Some((at, h)) = cache().lock_recover().get(&key)
            && at.elapsed() < HISTORY_TTL
        {
            return h.clone();
        }
        let flight = {
            let mut running = flights().lock_recover();
            match running.get(&key) {
                Some(f) => Ok(f.clone()),
                None => {
                    let f = Arc::new(Flight::default());
                    running.insert(key.clone(), f.clone());
                    Err(f)
                }
            }
        };
        match flight {
            Ok(joined) => {
                let answer = joined.wait();
                if started_since_arrival && let Some(h) = answer {
                    return h;
                }
                started_since_arrival = true;
            }
            Err(flight) => {
                let id = IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                scanning().lock_recover().insert(id, (key.0.clone(), false));
                let mut landing = Landing {
                    id,
                    key: key.clone(),
                    flight,
                    history: None,
                };
                let h = Arc::new(scan());
                // The cache lock first: a [`written`] past the check below cannot get to the cache
                // before this entry is in it, and it drops the entry then.
                let mut c = cache().lock_recover();
                let overtaken = scanning()
                    .lock_recover()
                    .remove(&id)
                    .is_none_or(|(_, dirty)| dirty);
                if overtaken {
                    evict_expired(&mut c, Instant::now());
                } else {
                    cache_insert(&mut c, key, h.clone(), Instant::now());
                }
                drop(c);
                landing.history = Some(h.clone());
                return h;
            }
        }
    }
}

/// Drop the cached histories older than [`HISTORY_TTL`] at `now`: nothing reads them again, and
/// a folder no longer under review, or a camera asked about once, would otherwise keep its
/// history (up to [`HISTORY_CAP`] decisions) for the life of the process (audit 2026-11, RA-091).
/// The same rule as the collector's brief summaries.
fn evict_expired(c: &mut Cache, now: Instant) {
    c.retain(|_, (at, _)| now.saturating_duration_since(*at) < HISTORY_TTL);
}

/// Cache `h` for `key` as of `now`, the expired entries dropped first ([`evict_expired`]): the
/// cache holds only what was asked for within the last [`HISTORY_TTL`].
fn cache_insert(c: &mut Cache, key: Key, h: Arc<History>, now: Instant) {
    evict_expired(c, now);
    c.insert(key, (now, h));
}

/// Drop the cached histories of `dir`, and keep a scan of it running now from being cached (it
/// may have read the files before what made the caller drop them), as [`written`] does.
pub fn invalidate(dir: &Path) {
    let root = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    for (d, dirty) in scanning().lock_recover().values_mut() {
        *dirty |= *d == root;
    }
    cache().lock_recover().retain(|(d, _), _| *d != root);
}

/// A label file at `path` was written: drop the cached histories of the folders holding it, and
/// keep a scan of them running now from being cached (every label write goes through here,
/// [`super::write`] and friends).
pub fn written(path: &Path) {
    let canon = path.canonicalize().ok();
    let under = |d: &Path| path.starts_with(d) || canon.as_ref().is_some_and(|c| c.starts_with(d));
    for (d, dirty) in scanning().lock_recover().values_mut() {
        *dirty |= under(d);
    }
    let mut c = cache().lock_recover();
    if !c.is_empty() {
        c.retain(|(d, _), _| !under(d));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
