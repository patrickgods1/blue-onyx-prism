//! The index's tests, and the hooks other modules' tests use to make a small folder take an index
//! ([`force`], [`unforce`], [`fast_timing`], [`hold`]). Tests run side by side and the index is
//! one per process, so a forced folder is its own group: its index is independent of every other
//! test's ([`super::same_group`]).
//!
//! The test that matters is [`equivalence`]: for a seeded folder holding every case `queue::build`
//! knows, and a grid of filters and `after` values, the index's JSON equals the walk's, whole,
//! after a build, after writes through the real writers, after direct edits and a scan, and after
//! a full pass. The Recommended order is compared with and without a populated [`Steer`] (a
//! recall table, a parked spot) on frames of every need cue ([`need_frames`]).

use super::Timing;
use crate::sync::LockExt as _;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::Duration;

/// A held build: the walk stops before its next frame until the [`Hold`] goes.
#[derive(Debug, Default)]
struct Gate {
    /// Still held.
    held: Mutex<bool>,
    /// Rung when the hold goes, and when a walk reaches it.
    rung: Condvar,
    /// Walks that reached it while held.
    reached: AtomicU64,
    /// Frames walked before it holds.
    after: u64,
}

/// What a test asked of one folder.
#[derive(Debug, Clone)]
struct Forced {
    group: u64,
    timing: Option<Timing>,
    gate: Option<Arc<Gate>>,
    /// The walk panics at its frame number this many.
    panic_at: Option<u64>,
    /// Frames walked, every walk of the folder.
    frames: Arc<AtomicU64>,
    /// How far the walks' clock is ahead of the real one.
    ahead: Option<Duration>,
    /// Whether the last query of the folder was answered by the index.
    served: bool,
    /// The ceiling of the folder's index from now on, the running one too ([`set_ceiling_now`]).
    ceiling_now: Option<usize>,
}

static FORCED: LazyLock<Mutex<HashMap<PathBuf, Forced>>> = LazyLock::new(Mutex::default);
static GROUPS: AtomicU64 = AtomicU64::new(1);

/// The forced entry of `dir`, as given or canonical. A leaf lock.
fn with<T>(dir: &Path, f: impl FnOnce(&mut Forced) -> T) -> Option<T> {
    let mut forced = FORCED.lock_recover();
    if forced.contains_key(dir) {
        return forced.get_mut(dir).map(f);
    }
    let canon = dir.canonicalize().ok()?;
    forced
        .iter_mut()
        .find(|(k, _)| k.canonicalize().ok().as_deref() == Some(&canon))
        .map(|(_, v)| f(v))
}

/// The times a test index uses unless a test changes them: real, except that a query waits for
/// the build as long as it takes, so a forced answer is complete and the same on a slow machine.
fn settled() -> Timing {
    Timing {
        wait: Duration::from_secs(30),
        ..Timing::REAL
    }
}

/// Make `dir` take an index whatever its size (a folder of a few frames too), with times that
/// make every answer complete: a query waits for the build. Its own group: other tests' indexes
/// are not touched. Calling it again keeps what was set.
pub(crate) fn force(dir: &Path) {
    let mut forced = FORCED.lock_recover();
    forced.entry(dir.to_path_buf()).or_insert_with(|| Forced {
        group: GROUPS.fetch_add(1, Ordering::Relaxed),
        timing: Some(settled()),
        gate: None,
        panic_at: None,
        frames: Arc::default(),
        ahead: None,
        served: false,
        ceiling_now: None,
    });
}

/// `dir` walks again; its index, if any, is dropped.
pub(crate) fn unforce(dir: &Path) {
    let canon = dir.canonicalize().ok();
    FORCED
        .lock_recover()
        .retain(|k, _| k != dir && (canon.is_none() || k.canonicalize().ok() != canon));
    let mut hub = super::HUB.lock_recover();
    hub.clear_where(|i| i.dir == dir);
    hub.refused.retain(|r| r.dir != dir);
}

/// [`force`], and the background passes come every 25 ms (a stale day after 1 ms), so a test sees
/// a scan within a moment. A query still waits for the build. Call before the folder's first query.
pub(crate) fn fast_timing(dir: &Path) {
    force(dir);
    set_timing(dir, |t| {
        t.refresh = Duration::from_millis(25);
        t.pause = Duration::from_millis(1);
    });
}

/// Change the times of `dir`'s next index (not one running now).
pub(super) fn set_timing(dir: &Path, change: impl FnOnce(&mut Timing)) {
    force(dir);
    with(dir, |f| {
        let mut t = f.timing.unwrap_or_else(settled);
        change(&mut t);
        f.timing = Some(t);
    });
}

/// Put `dirs` in one group, as the real folders are: a query of one drops the index of another.
pub(super) fn force_together(dirs: &[&Path]) {
    let group = GROUPS.fetch_add(1, Ordering::Relaxed);
    for dir in dirs {
        force(dir);
        with(dir, |f| f.group = group);
    }
}

/// A held build of `dir`'s index: every walk stops before its next frame until this goes, and a
/// query answers at once (with `indexing`) instead of waiting.
#[derive(Debug)]
#[must_use = "the hold ends when this is dropped"]
pub(crate) struct Hold {
    dir: PathBuf,
    gate: Arc<Gate>,
}

impl Hold {
    /// Wait until a walk is stopped at the hold (at most 10 s): true when it is.
    pub(crate) fn reached(&self) -> bool {
        let held = self.gate.held.lock_recover();
        let (_held, timeout) = self
            .gate
            .rung
            .wait_timeout_while(held, Duration::from_secs(10), |_| {
                self.gate.reached.load(Ordering::Acquire) == 0
            })
            .unwrap_or_else(|e| e.into_inner());
        !timeout.timed_out()
    }

    /// Let the walk go on.
    pub(crate) fn release(self) {}
}

impl Drop for Hold {
    fn drop(&mut self) {
        *self.gate.held.lock_recover() = false;
        self.gate.rung.notify_all();
        with(&self.dir, |f| {
            if f.gate.as_ref().is_some_and(|g| Arc::ptr_eq(g, &self.gate)) {
                f.gate = None;
            }
        });
    }
}

/// Hold the walks of `dir` (forced) before their next frame. Take it before the first query.
pub(crate) fn hold(dir: &Path) -> Hold {
    hold_after(dir, 0)
}

/// [`hold`] once `frames` more frames are walked.
pub(super) fn hold_after(dir: &Path, frames: u64) -> Hold {
    force(dir);
    let walked = with(dir, |f| f.frames.load(Ordering::Acquire)).unwrap_or(0);
    let gate = Arc::new(Gate {
        held: Mutex::new(true),
        after: walked + frames,
        ..Gate::default()
    });
    with(dir, |f| f.gate = Some(gate.clone()));
    Hold {
        dir: dir.to_path_buf(),
        gate,
    }
}

/// Make the walk of `dir` panic at its frame number `at` (from 0, across its walks).
pub(super) fn panic_at(dir: &Path, at: u64) {
    force(dir);
    with(dir, |f| f.panic_at = Some(at));
}

/// Walks of `dir` stat as if it were `ahead` later: nothing written now is racy then.
pub(super) fn set_clock_ahead(dir: &Path, ahead: Duration) {
    force(dir);
    with(dir, |f| f.ahead = Some(ahead));
}

/// The index of `dir`, the running one included, may take `bytes` from now on: its walks look at
/// this as they go ([`super::Index::ceiling`]).
pub(super) fn set_ceiling_now(dir: &Path, bytes: usize) {
    force(dir);
    with(dir, |f| f.ceiling_now = Some(bytes));
}

/// See [`set_ceiling_now`].
pub(super) fn ceiling_now(dir: &Path) -> Option<usize> {
    with(dir, |f| f.ceiling_now).flatten()
}

/// See [`set_clock_ahead`].
pub(super) fn clock_ahead(dir: &Path) -> Option<Duration> {
    with(dir, |f| f.ahead).flatten()
}

/// Make `index` idle now, as if its last query were longer ago than its `idle` time, and wake its
/// thread. The flag is set under the hub's lock, which the thread holds from its idle check until
/// it waits on `CHANGED`, so the wake cannot fall between the two.
pub(super) fn make_idle(index: &super::Index) {
    {
        let _hub = super::HUB.lock_recover();
        index.idle_now.store(true, Ordering::Release);
    }
    super::CHANGED.notify_all();
}

/// Frames the walks of `dir` read so far.
pub(super) fn frames_walked(dir: &Path) -> u64 {
    with(dir, |f| f.frames.load(Ordering::Acquire)).unwrap_or(0)
}

/// Whether the last `/next` of `dir` was answered by its index (false: walked, or not forced).
pub(crate) fn served(dir: &Path) -> bool {
    with(dir, |f| f.served).unwrap_or(false)
}

/// The need cache of `dir`'s index: parts made and parts served again (0, 0 without an index).
pub(crate) fn need_parts(dir: &Path) -> (u64, u64) {
    super::HUB
        .lock_recover()
        .current
        .iter()
        .find(|c| c.index.dir == dir)
        .map_or((0, 0), |c| {
            (
                c.index.need.made.load(Ordering::Relaxed),
                c.index.need.hits.load(Ordering::Relaxed),
            )
        })
}

/// See [`served`].
pub(super) fn note_served(dir: &Path, by_index: bool) {
    with(dir, |f| f.served = by_index);
}

/// Whether a test asked for an index of `dir`.
pub(super) fn forced(dir: &Path) -> bool {
    with(dir, |_| ()).is_some()
}

/// The times a test set for `dir`.
pub(super) fn timing(dir: &Path) -> Option<Timing> {
    with(dir, |f| f.timing).flatten()
}

/// Whether a walk of `dir` is held: a query does not wait.
pub(super) fn held(dir: &Path) -> bool {
    with(dir, |f| f.gate.is_some()).unwrap_or(false)
}

/// Whether `a` and `b` share one index.
pub(super) fn same_group(a: &Path, b: &Path) -> bool {
    let (ga, gb) = (with(a, |f| f.group), with(b, |f| f.group));
    ga.is_some() && ga == gb
}

/// Called by a walk before each frame of `dir`.
pub(super) fn walk_point(dir: &Path) {
    let Some((gate, panic_at, frames)) =
        with(dir, |f| (f.gate.clone(), f.panic_at, f.frames.clone()))
    else {
        return;
    };
    let n = frames.fetch_add(1, Ordering::AcqRel);
    assert!(
        panic_at != Some(n),
        "test panic in the walk of {}",
        dir.display()
    );
    if let Some(gate) = gate.filter(|g| n >= g.after) {
        let mut held = gate.held.lock_recover();
        if *held {
            gate.reached.fetch_add(1, Ordering::AcqRel);
            gate.rung.notify_all();
        }
        while *held {
            held = gate.rung.wait(held).unwrap_or_else(|e| e.into_inner());
        }
    }
}

#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
mod cases {
    use super::super::super::bulk::{self, Wanted};
    use super::super::super::export;
    use super::super::super::need::{self, Steer};
    use super::super::super::overlaps::{Suggestion, Verdict};
    use super::super::super::queue::{
        self, AutoFilter, Filters, Order, QueueSource, StatusFilter, TimeRange,
    };
    use super::super::super::recall::{Measured, Run, Slice};
    use super::super::super::recommend;
    use super::super::super::{
        AutoInfo, AutoRun, BoxState, Frame, LABELS_SUFFIX, LabelBox, LabelFile, Origin,
        RejectReason, Source, Status, Triage, VlmCheck,
    };
    use super::super::super::{refine, statics};
    use super::super::Indexing;
    use super::super::refresh::Pass;
    use super::super::{Answer, DIRTY_MAX, HUB, Index};
    use super::*;
    use crate::clock::Zone;
    use crate::collect::layout::{self, INDEX_FILE, REVIEW_QUEUE_FILE};
    use crate::collect::record::{
        Bucket, Det, IndexLine, Provenance, Record, Suppressed, VerifyCandidate, VerifyInfo,
        empty_record,
    };
    use crate::sync::RwLockExt as _;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::RwLock;
    use std::time::Instant;

    /// A folder of its own, removed with its index when the test ends, failed or not.
    struct Dir(crate::test_dirs::TempDir);

    impl Dir {
        fn new() -> Self {
            let dir = crate::test_dirs::TempDir::new("index");
            force(&dir);
            Self(dir)
        }
    }

    impl std::ops::Deref for Dir {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            unforce(&self.0);
        }
    }

    /// The index of `dir` now.
    fn index_of(dir: &Path) -> Option<Arc<Index>> {
        HUB.lock_recover()
            .current
            .iter()
            .find(|c| c.index.dir == dir)
            .map(|c| c.index.clone())
    }

    /// xorshift: the same folder for the same seed.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
        }

        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % n as u64).unwrap()
        }

        fn one_in(&mut self, n: usize) -> bool {
            self.below(n) == 0
        }

        fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
            xs[self.below(xs.len())].clone()
        }

        fn score(&mut self) -> f32 {
            self.below(100) as f32 / 100.0
        }
    }

    const SCENES: [&str; 3] = ["day", "night", "ir"];
    const CAMERAS: [&str; 3] = ["gate", "yard", "porch"];
    const DATES: [&str; 3] = ["2026-10-20", "2026-10-21", "2026-10-22"];
    /// `motorbike` maps onto `motorcycle`; `plant` is of no wanted class.
    const CLASSES: [&str; 6] = ["person", "car", "dog", "truck", "motorbike", "plant"];
    /// Places that stack (0, 1), nest (0, 2) and stand apart (3, 4).
    const PLACES: [[f32; 4]; 5] = [
        [0.0, 0.0, 40.0, 40.0],
        [1.0, 1.0, 40.0, 40.0],
        [5.0, 5.0, 25.0, 25.0],
        [100.0, 100.0, 140.0, 150.0],
        [200.0, 10.0, 260.0, 90.0],
    ];

    /// The sidecar times of the made-up frames ([`sidecar`]).
    const TIMES: [&str; 10] = [
        "2026-10-21T00:00:00Z",
        "2026-10-21T00:00:01Z",
        "2026-10-21T00:00:01Z",
        "2026-10-21T00:00:40.500Z",
        "2026-10-21T00:02:00Z",
        "2026-10-21T00:02:30Z",
        "2026-10-21T03:00:00Z",
        "2026-10-21T03:00:59.999Z",
        "2026-10-21T23:59:59Z",
        "half past nine",
    ];

    fn wanted_a() -> (Vec<String>, Vec<String>) {
        let classes = ["person", "car", "dog", "truck", "motorcycle"];
        (classes.map(String::from).to_vec(), Vec::new())
    }

    fn wanted_b() -> (Vec<String>, Vec<String>) {
        (
            ["person", "car", "dog"].map(String::from).to_vec(),
            vec!["dog".to_string()],
        )
    }

    fn det(rng: &mut Rng) -> Det {
        Det {
            label: rng.pick(&CLASSES).into(),
            score: rng.score(),
            bbox: rng.pick(&PLACES),
        }
    }

    /// What an import writes ([`crate::training::import`]): `kind` with `offset` seconds from
    /// the video's start.
    fn import_provenance(kind: &str, offset: Option<f64>) -> Provenance {
        Provenance {
            import_id: "20261021-000000-abcd".into(),
            kind: kind.into(),
            path: Some("Garage.20261021_050000_1.mp4".into()),
            license: "own".into(),
            license_confirmed: true,
            time_offset_s: offset,
            ..Provenance::default()
        }
    }

    fn sidecar(rng: &mut Rng, scene: &str, camera: &str, stem: &str) -> Record {
        let mut r = empty_record();
        r.id = stem.into();
        r.scene = scene.into();
        r.camera = camera.into();
        // Few values: ties that only the path breaks, and events of the Recommended order: frames
        // seconds apart, gaps of over a minute, hours apart, a time that does not parse.
        r.timestamp = TIMES[rng.below(TIMES.len())].into();
        r.threshold = 0.5;
        // By the stem, not `rng`: most frames have a size, some none (their boxes have no region).
        if !(recommend::pool_hash(stem) >> 40).is_multiple_of(7) {
            (r.width, r.height) = (640, 480);
        }
        // Now and then an imported frame: of an image folder or with no time within its source an
        // event of its own, of a video one that chains.
        r.model = match rng.below(12) {
            11 => recommend::IMPORT_MODEL.into(),
            n => format!("m{}", n % 3),
        };
        if r.model == recommend::IMPORT_MODEL {
            // By the stem, not `rng`: the other frames stay what they were. FNV-1a mixes its high
            // bits best.
            r.provenance = match (recommend::pool_hash(stem) >> 32) % 4 {
                0 => None,
                1 => Some(import_provenance("image", None)),
                2 => Some(import_provenance("video", None)),
                n => Some(import_provenance("video", Some(n as f64 * 2.5))),
            };
        }
        let n = rng.below(4);
        r.buckets = (0..n).map(|_| rng.pick(&Bucket::ALL)).collect();
        if rng.one_in(8) {
            r.matched = vec![Bucket::Disagreement];
        }
        r.predictions = (0..rng.below(3)).map(|_| det(rng)).collect();
        r.raw = r.predictions.clone();
        r.raw.extend((0..rng.below(2)).map(|_| det(rng)));
        r.below_threshold = (0..rng.below(2)).map(|_| det(rng)).collect();
        r.suppressed = (0..rng.below(3))
            .map(|_| {
                let d = det(rng);
                Suppressed {
                    label: d.label,
                    score: d.score,
                    bbox: d.bbox,
                    reason: "night_threshold".into(),
                }
            })
            .collect();
        if rng.one_in(6) {
            r.verify = Some(VerifyInfo {
                candidates: vec![VerifyCandidate {
                    label: "person".into(),
                    score: 0.6,
                    bbox: PLACES[0],
                    outcome: rng.pick(&["rejected", "kept"]).into(),
                }],
                ..VerifyInfo::default()
            });
        }
        r
    }

    fn a_box(rng: &mut Rng) -> LabelBox {
        let source = rng.pick(&[Source::Model, Source::Auto, Source::Auto, Source::Human]);
        let state = rng.pick(&[
            BoxState::Pending,
            BoxState::Pending,
            BoxState::Pending,
            BoxState::Accepted,
            BoxState::Rejected,
            BoxState::Rejected,
            BoxState::Added,
        ]);
        let mut b = LabelBox {
            label: rng.pick(&CLASSES).into(),
            bbox: rng.pick(&PLACES),
            source,
            score: Some(rng.score()),
            state,
            origin: (source == Source::Model).then(|| {
                rng.pick(&[
                    Origin::Prediction,
                    Origin::Suppressed,
                    Origin::BelowThreshold,
                ])
            }),
            reason: None,
            model_label: rng.one_in(10).then(|| "motorbike".into()),
            orig_bbox: rng.one_in(12).then_some(PLACES[3]),
            difficult: rng.one_in(10),
            reject_reason: None,
            auto: AutoInfo::default(),
        };
        if state == BoxState::Rejected {
            b.reason = rng
                .pick(&[
                    None,
                    None,
                    None,
                    Some(bulk::DISMISSED_REASON),
                    Some(bulk::SPOT_DISMISSED_REASON),
                    Some(bulk::SIZE_FLOOR_REASON),
                    Some(bulk::LOW_SCORE_REASON),
                    Some(bulk::OTHER_CLASS_REASON),
                ])
                .map(String::from);
            b.reject_reason = rng.pick(&[
                None,
                None,
                Some(RejectReason::Duplicate),
                Some(RejectReason::TooSmall),
                Some(RejectReason::FalsePositive),
                Some(RejectReason::Other("newer".into())),
            ]);
        }
        if source != Source::Human {
            b.auto.triage = rng.pick(&[None, Some(Triage::Review), Some(Triage::Accept)]);
            for name in ["gdino", "rfdetr", "m1"] {
                if rng.one_in(2) {
                    b.auto.labelers.insert(name.into(), rng.score());
                }
            }
            b.auto.likely = rng.one_in(4);
            b.auto.audit = rng.one_in(3);
            b.auto.auto_label = rng.one_in(8).then(|| "car".into());
            if rng.one_in(5) {
                let ok = rng.one_in(2);
                b.auto.vlm = Some(VlmCheck {
                    model: "qwen".into(),
                    answer: if ok { "yes" } else { "no" }.into(),
                    expected: "yes".into(),
                    ok,
                });
            }
        }
        b
    }

    fn a_label_file(rng: &mut Rng) -> LabelFile {
        let mut boxes: Vec<LabelBox> = (0..rng.below(6)).map(|_| a_box(rng)).collect();
        let mut suggestions = Vec::new();
        if !boxes.is_empty() && rng.one_in(2) {
            // A pair a suggestion is about: one object, a box nested in another.
            boxes[0].bbox = PLACES[0];
            let mut twin = boxes[0].clone();
            twin.bbox = rng.pick(&[PLACES[1], PLACES[2]]);
            twin.state = BoxState::Pending;
            twin.orig_bbox = None;
            twin.model_label = None;
            twin.source = Source::Auto;
            boxes.insert(1, twin);
            boxes[0].state = rng.pick(&[BoxState::Pending, BoxState::Accepted]);
        }
        if boxes.len() >= 2 && rng.one_in(2) {
            let verdict = rng.pick(&[
                Verdict::DropA,
                Verdict::DropB,
                Verdict::TwoObjects,
                Verdict::Unclear,
            ]);
            let low = rng.one_in(4);
            suggestions.push(Suggestion {
                a: boxes[0].bbox,
                b: boxes[1].bbox,
                verdict,
                why: "x".into(),
                kept_score: (!low).then(|| rng.score()),
                other_score: (!low).then(|| rng.score()),
                low_confidence: low,
                weak: rng.one_in(4),
            });
        }
        // From a generator of their own, so the folders of the other cases stay as they were.
        let mut own = Rng::new(rng.0 ^ 0x5eed);
        let refine = if own.one_in(2) {
            suggestions_for(&mut own, &boxes)
        } else {
            Vec::new()
        };
        let status = rng.pick(&[
            Status::Unreviewed,
            Status::Unreviewed,
            Status::Reviewed,
            Status::Reviewed,
            Status::Skipped,
        ]);
        let repeat_spot = rng.one_in(4);
        if repeat_spot && status == Status::Unreviewed && rng.one_in(2) {
            // Spot edits settled every box: a repeat-only frame.
            for b in &mut boxes {
                b.state = BoxState::Accepted;
                b.auto.vlm = None;
            }
        }
        LabelFile {
            status,
            empty_confirmed: rng.one_in(8),
            boxes,
            reviewed_at: (status != Status::Unreviewed || rng.one_in(6))
                .then(|| "2026-10-22T00:00:00Z".into()),
            disagreement: rng
                .one_in(6)
                .then(|| rng.pick(&["model m: 1 new box", "sam3: 2 boxes"]).into()),
            auto_run: rng.one_in(3).then(|| AutoRun {
                at: "2026-10-22T00:00:00Z".into(),
                labeler: "gdino + rfdetr".into(),
                classes: Vec::new(),
            }),
            repeat_spot,
            overlaps_checked: rng.one_in(8),
            overlap_suggestions: suggestions,
            refine,
            ..LabelFile::default()
        }
    }

    /// Suggestions of the dataset check on `boxes`: every kind, on a box or at a place, some with
    /// the target's label, some answered, some stale, some of an unwanted class.
    fn suggestions_for(rng: &mut Rng, boxes: &[LabelBox]) -> Vec<refine::Suggestion> {
        let mut out = Vec::new();
        for _ in 0..1 + rng.below(3) {
            let kind = rng.pick(&[
                refine::Kind::Add,
                refine::Kind::Add,
                refine::Kind::Tighten,
                refine::Kind::Tighten,
                refine::Kind::Relabel,
                refine::Kind::Relabel,
                refine::Kind::Relabel,
                refine::Kind::Verify,
                refine::Kind::Verify,
            ]);
            let on = (!boxes.is_empty() && !rng.one_in(6)).then(|| rng.pick(boxes));
            let target = on.as_ref().map_or_else(|| rng.pick(&PLACES), |b| b.bbox);
            let add = kind == refine::Kind::Add;
            out.push(refine::Suggestion {
                kind,
                target: (!add).then_some(target),
                target_label: (!add && rng.one_in(2)).then(|| {
                    on.as_ref()
                        .map_or_else(|| "car".into(), |b| b.label.clone())
                }),
                bbox: match kind {
                    refine::Kind::Add => Some(rng.pick(&PLACES)),
                    refine::Kind::Tighten => Some(rng.pick(&PLACES)),
                    _ => None,
                },
                label: matches!(kind, refine::Kind::Add | refine::Kind::Relabel)
                    .then(|| rng.pick(&CLASSES).into()),
                score: (!rng.one_in(5)).then(|| rng.score()),
                why: "x".into(),
                spot: None,
                answer: rng
                    .one_in(5)
                    .then(|| rng.pick(&[refine::Answer::Dismissed, refine::Answer::Kept])),
                run: "r1".into(),
            });
        }
        out
    }

    /// Label files every folder has, whatever the seed: what a random one rarely is.
    fn anchors() -> Vec<LabelFile> {
        let b = |state: BoxState, audit: bool| LabelBox {
            label: "car".into(),
            bbox: PLACES[3],
            source: Source::Auto,
            score: Some(0.3),
            state,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: AutoInfo {
                audit,
                ..AutoInfo::default()
            },
        };
        let reviewed = LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes: vec![
                b(BoxState::Rejected, true),
                LabelBox {
                    bbox: PLACES[4],
                    ..b(BoxState::Accepted, true)
                },
                LabelBox {
                    bbox: PLACES[0],
                    ..b(BoxState::Rejected, false)
                },
            ],
            ..LabelFile::default()
        };
        let mut agreed = b(BoxState::Pending, false);
        agreed.auto.labelers = [("gdino".to_string(), 0.4), ("rfdetr".to_string(), 0.5)].into();
        let both = LabelFile {
            boxes: vec![
                agreed.clone(),
                LabelBox {
                    bbox: PLACES[4],
                    ..agreed
                },
            ],
            ..LabelFile::default()
        };
        let mut sure = b(BoxState::Pending, false);
        sure.auto.triage = Some(Triage::Accept);
        let accept = LabelFile {
            boxes: vec![sure],
            ..LabelFile::default()
        };
        // One live suggestion of every kind, and a frame where only a verify is.
        let s = |kind: refine::Kind, target: Option<[f32; 4]>, bbox, label: Option<&str>| {
            refine::Suggestion {
                kind,
                target,
                target_label: None,
                bbox,
                label: label.map(String::from),
                score: Some(0.6),
                why: "x".into(),
                spot: None,
                answer: None,
                run: "r1".into(),
            }
        };
        let checked = LabelFile {
            boxes: vec![
                b(BoxState::Accepted, false),
                LabelBox {
                    label: "person".into(),
                    bbox: PLACES[4],
                    ..b(BoxState::Accepted, false)
                },
            ],
            refine: vec![
                s(refine::Kind::Add, None, Some(PLACES[0]), Some("dog")),
                s(
                    refine::Kind::Tighten,
                    Some(PLACES[3]),
                    Some(PLACES[1]),
                    None,
                ),
                s(refine::Kind::Relabel, Some(PLACES[4]), None, Some("dog")),
                s(refine::Kind::Verify, Some(PLACES[3]), None, None),
            ],
            ..reviewed.clone()
        };
        let verify_only = LabelFile {
            refine: vec![s(refine::Kind::Verify, Some(PLACES[3]), None, None)],
            ..checked.clone()
        };
        vec![
            reviewed.clone(),
            reviewed,
            both,
            accept.clone(),
            accept,
            // Copies: strength ties only the timestamp and the path break.
            checked.clone(),
            checked.clone(),
            checked,
            verify_only,
        ]
    }

    fn review_line(rel: &str, scene: &str, camera: &str, buckets: &[Bucket]) -> String {
        serde_json::json!({
            "version": 1, "frame": rel, "sidecar": rel.replace(".jpg", ".json"), "id": "x",
            "buckets": buckets, "scene": scene, "camera": camera,
            "queued_at": "2026-10-21T00:00:00Z",
        })
        .to_string()
    }

    fn index_line(r: &Record) -> String {
        serde_json::to_string(&IndexLine::of(r, 1)).unwrap()
    }

    /// One frame on disk with its sidecar (both, unless a case takes one away), and maybe a label
    /// file; its sidecar.
    fn put(dir: &Path, rng: &mut Rng, rel: &str, anchor: Option<&LabelFile>) -> Record {
        let r = layout::parse_rel(rel).unwrap();
        let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
        std::fs::create_dir_all(&day).unwrap();
        let rec = sidecar(rng, &r.scene, &r.camera, &r.stem);
        let jpg = day.join(format!("{}.jpg", r.stem));
        let json = day.join(format!("{}.json", r.stem));
        let labels = day.join(format!("{}{LABELS_SUFFIX}", r.stem));
        std::fs::write(&jpg, b"x").unwrap();
        std::fs::write(&json, serde_json::to_vec(&rec).unwrap()).unwrap();
        if let Some(f) = anchor {
            std::fs::write(&labels, serde_json::to_vec(f).unwrap()).unwrap();
            return rec;
        }
        match rng.below(20) {
            0..=4 => {}
            5 => std::fs::write(&labels, b"{ not json").unwrap(),
            6 => std::fs::write(&json, b"{ not json").unwrap(),
            7 => std::fs::remove_file(&jpg).unwrap(),
            8 => {
                std::fs::remove_file(&json).unwrap();
                std::fs::write(&labels, b"{}").unwrap();
            }
            _ => {
                let f = a_label_file(rng);
                std::fs::write(&labels, serde_json::to_vec(&f).unwrap()).unwrap();
            }
        }
        rec
    }

    fn rel_of(i: usize, rng: &mut Rng) -> String {
        let (scene, camera, date) = (rng.pick(&SCENES), rng.pick(&CAMERAS), rng.pick(&DATES));
        format!("{scene}/{camera}/{date}/20261021T{i:06}000Z_f{i}.jpg")
    }

    /// A folder of `n` frames with every case the walk meets (see the module doc), `foreign`:
    /// with index lines naming frames of another folder. The frames it made.
    fn generate(dir: &Path, seed: u64, n: usize, foreign: bool) -> Vec<String> {
        let mut rng = Rng::new(seed);
        let mut rels = Vec::new();
        let mut index: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut queue: Vec<String> = Vec::new();
        let anchors = anchors();
        for i in 0..n + anchors.len() {
            let rel = rel_of(i, &mut rng);
            let rec = put(dir, &mut rng, &rel, i.checked_sub(n).map(|a| &anchors[a]));
            let r = layout::parse_rel(&rel).unwrap();
            let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
            if !rng.one_in(10) {
                let text = index.entry(day.join(INDEX_FILE)).or_default();
                text.push_str(&index_line(&rec));
                text.push('\n');
            }
            if rng.one_in(2) {
                // A review line may disagree with the path it names, and repeat.
                let (scene, camera) = match rng.below(6) {
                    0 => ("day", "elsewhere"),
                    1 => (r.scene.as_str(), "elsewhere"),
                    _ => (r.scene.as_str(), r.camera.as_str()),
                };
                let buckets: Vec<Bucket> =
                    (0..rng.below(3)).map(|_| rng.pick(&Bucket::ALL)).collect();
                queue.push(review_line(&rel, scene, camera, &buckets));
                if rng.one_in(10) {
                    queue.push(review_line(&rel, "night", "again", &[]));
                }
            }
            rels.push(rel);
        }
        // Damaged lines, a day folder with no index file, a review line for a frame long gone and
        // one naming a sidecar.
        if let Some((path, text)) = index.iter_mut().next() {
            text.push_str("{ damaged\n");
            let _ = path;
        }
        if let Some(path) = index.keys().nth(1).cloned() {
            index.remove(&path);
        }
        if foreign {
            // Lines naming a frame of another camera folder, existing or not.
            if let Some(text) = index.values_mut().next() {
                let mut rec = empty_record();
                let other = rels.iter().find(|r| r.contains("/porch/")).cloned();
                if let Some(other) = other {
                    let o = layout::parse_rel(&other).unwrap();
                    rec.id = o.stem.clone();
                    rec.scene = o.scene.clone();
                    rec.camera = "porch".into();
                    text.push_str(&index_line(&rec));
                    text.push('\n');
                }
                rec.id = "20261021T999999000Z_nowhere".into();
                rec.camera = "nowhere".into();
                text.push_str(&index_line(&rec));
                text.push('\n');
            }
        }
        queue.push(review_line(
            "ir/gate/2026-01-01/20260101T000000000Z_gone.jpg",
            "ir",
            "lost-camera",
            &[Bucket::Positive],
        ));
        queue.push(review_line(
            &rels[1].replace(".jpg", ".json"),
            "ir",
            "sidecar-line",
            &[],
        ));
        queue.push("{ damaged".into());
        for i in (1..queue.len()).rev() {
            queue.swap(i, rng.below(i + 1));
        }
        for (path, text) in index {
            std::fs::write(path, text).unwrap();
        }
        let text: String = queue.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(dir.join(REVIEW_QUEUE_FILE), text).unwrap();
        rels
    }

    /// Frames that make `balance=class` weigh a camera's proposals: on `drive`, reviewed frames that
    /// kept a car and rejected a dog proposal each; one unreviewed likely dog on `drive` and the
    /// same on `lane`, a camera with no history. The two unreviewed ones, (drive, lane).
    fn precision_frames(dir: &Path, seed: u64, rels: &mut Vec<String>) -> (String, String) {
        let mut rng = Rng::new(seed ^ 0xd09);
        let b = |label: &str, state: BoxState, at: usize| LabelBox {
            label: label.into(),
            bbox: PLACES[at],
            source: Source::Auto,
            score: Some(0.9),
            state,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: (state == BoxState::Rejected).then_some(RejectReason::FalsePositive),
            auto: AutoInfo::default(),
        };
        let reviewed = LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes: vec![
                b("car", BoxState::Accepted, 3),
                b("dog", BoxState::Rejected, 4),
            ],
            ..LabelFile::default()
        };
        let pending = LabelFile {
            boxes: vec![b("dog", BoxState::Pending, 4)],
            ..LabelFile::default()
        };
        let mut index: BTreeMap<PathBuf, String> = BTreeMap::new();
        let mut put_one = |camera: &str, i: usize, f: &LabelFile| {
            let rel = format!("day/{camera}/2026-10-20/20261021T{i:06}000Z_p{i}.jpg");
            let rec = put(dir, &mut rng, &rel, Some(f));
            let r = layout::parse_rel(&rel).unwrap();
            let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
            let text = index.entry(day.join(INDEX_FILE)).or_default();
            text.push_str(&index_line(&rec));
            text.push('\n');
            rels.push(rel.clone());
            rel
        };
        for i in 0..24 {
            put_one("drive", 500 + i, &reviewed);
        }
        let on_drive = put_one("drive", 600, &pending);
        let on_lane = put_one("lane", 601, &pending);
        for (path, text) in index {
            std::fs::write(path, text).unwrap();
        }
        (on_drive, on_lane)
    }

    /// A camera's steady activity for the Recommended order: 14 frames 50 s apart on one day
    /// folder, queued and indexed, so the first 13 span 600 s and the 14th starts another event;
    /// the 1st and 4th reviewed, the 6th skipped, the others unreviewed. The frames, in time order.
    fn event_frames(dir: &Path, seed: u64, rels: &mut Vec<String>) -> Vec<String> {
        let mut rng = Rng::new(seed ^ 0xe7e);
        let mut index = String::new();
        let mut chain = Vec::new();
        for i in 0..14u32 {
            let status = match i {
                0 | 3 => Status::Reviewed,
                5 => Status::Skipped,
                _ => Status::Unreviewed,
            };
            let f = LabelFile {
                status,
                reviewed_at: (status != Status::Unreviewed).then(|| "2026-10-22T00:00:00Z".into()),
                ..LabelFile::default()
            };
            // Stems out of time order: the event is by time, not by name.
            let rel = format!(
                "night/street/2026-10-21/20261021T{:06}000Z_e{i}.jpg",
                (i * 7) % 14
            );
            let mut rec = put(dir, &mut rng, &rel, Some(&f));
            let secs = 5 * 3600 + 50 * i;
            rec.timestamp = format!(
                "2026-10-21T{:02}:{:02}:{:02}.000Z",
                secs / 3600,
                secs / 60 % 60,
                secs % 60
            );
            // Two frames of an imported video: real times, so they chain like the rest.
            if i == 2 || i == 9 {
                rec.model = recommend::IMPORT_MODEL.into();
                rec.provenance = Some(import_provenance("video", Some(f64::from(i) * 50.034)));
            } else {
                rec.model = "m0".into();
            }
            let frame = Frame::resolve(dir, &rel).unwrap();
            std::fs::write(&frame.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
            index.push_str(&index_line(&rec));
            index.push('\n');
            rels.push(rel.clone());
            chain.push(rel);
        }
        // Imports amid the chain's times with none within their source: two images of a folder
        // 10 s apart and a video frame without an offset, each an event of its own. Their own
        // `rng`: the twins below stay what they were.
        let mut alone_rng = Rng::new(seed ^ 0xa10e);
        let mut alone = Vec::new();
        for (name, secs, kind) in [
            ("img0", 20, Some("image")),
            ("img1", 30, Some("image")),
            ("vid", 60, Some("video")),
            ("bare", 70, None),
        ] {
            let rel = format!("night/street/2026-10-21/20261021T0500{secs:02}000Z_{name}.jpg");
            let mut rec = put(dir, &mut alone_rng, &rel, Some(&LabelFile::default()));
            rec.timestamp = format!("2026-10-21T05:00:{secs:02}.000Z");
            rec.model = recommend::IMPORT_MODEL.into();
            rec.provenance = kind.map(|k| import_provenance(k, None));
            let frame = Frame::resolve(dir, &rel).unwrap();
            std::fs::write(&frame.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
            index.push_str(&index_line(&rec));
            index.push('\n');
            rels.push(rel.clone());
            alone.push(rel);
        }
        std::fs::write(dir.join("night/street/2026-10-21").join(INDEX_FILE), index).unwrap();
        layout::append_review(dir, &chain).unwrap();
        layout::append_review(dir, &alone).unwrap();
        // Twins, each alone in its day folder: the same key and time, only the path tells them
        // apart.
        let mut twin = sidecar(&mut rng, "night", "street", "20261021T090000000Z_twin");
        twin.timestamp = "2026-10-21T09:00:00.000Z".into();
        twin.model = "m1".into();
        let mut twins = Vec::new();
        for date in ["2026-10-22", "2026-10-23"] {
            let rel = format!("night/street/{date}/{}.jpg", twin.id);
            let day = dir.join("night/street").join(date);
            std::fs::create_dir_all(&day).unwrap();
            std::fs::write(day.join(format!("{}.jpg", twin.id)), b"x").unwrap();
            std::fs::write(
                day.join(format!("{}.json", twin.id)),
                serde_json::to_vec(&twin).unwrap(),
            )
            .unwrap();
            std::fs::write(
                day.join(format!("{}{LABELS_SUFFIX}", twin.id)),
                serde_json::to_vec(&LabelFile::default()).unwrap(),
            )
            .unwrap();
            std::fs::write(day.join(INDEX_FILE), format!("{}\n", index_line(&twin))).unwrap();
            rels.push(rel.clone());
            twins.push(rel);
        }
        layout::append_review(dir, &twins).unwrap();
        chain
    }

    /// The frames [`need_frames`] made, by what each is for.
    struct Cues {
        /// Unreviewed: a car at the parked spot of `lot`, and a truck (no class of the run).
        parked: String,
        truck: String,
        /// A pending "dog" the auto-labelers call a person (`auto_label`).
        suggested: String,
        /// Auto persons with a prediction on them, and without.
        seen: String,
        lost: String,
        /// The middle frame of a visit whose dog was decided before and after it.
        gap: String,
        /// No label file; the sidecar has a below-threshold person.
        bare: String,
    }

    /// The parked spot's box on a 640 x 480 frame: [0.1, 0.1, 0.3, 0.3].
    const PARKED: [f32; 4] = [64.0, 48.0, 192.0, 144.0];

    /// One frame of [`need_frames`] at `rel` and `time`, its sidecar edited by `edit`, with
    /// `labels` (None: no label file), queued and indexed.
    fn put_cue(
        dir: &Path,
        rel: &str,
        time: &str,
        edit: &dyn Fn(&mut Record),
        labels: Option<&LabelFile>,
    ) -> String {
        let r = layout::parse_rel(rel).unwrap();
        let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
        std::fs::create_dir_all(&day).unwrap();
        let mut rec = empty_record();
        rec.id = r.stem.clone();
        rec.scene = r.scene.clone();
        rec.camera = r.camera.clone();
        rec.timestamp = time.into();
        rec.threshold = 0.5;
        rec.model = "m0".into();
        (rec.width, rec.height) = (640, 480);
        edit(&mut rec);
        std::fs::write(day.join(format!("{}.jpg", r.stem)), b"x").unwrap();
        std::fs::write(
            day.join(format!("{}.json", r.stem)),
            serde_json::to_vec(&rec).unwrap(),
        )
        .unwrap();
        if let Some(l) = labels {
            std::fs::write(
                day.join(format!("{}{LABELS_SUFFIX}", r.stem)),
                serde_json::to_vec(l).unwrap(),
            )
            .unwrap();
        }
        let path = day.join(INDEX_FILE);
        let mut text = std::fs::read_to_string(&path).unwrap_or_default();
        text.push_str(&index_line(&rec));
        text.push('\n');
        std::fs::write(&path, text).unwrap();
        layout::append_review(dir, &[rel.to_string()]).unwrap();
        rel.to_string()
    }

    /// A box of `label` at `bbox` from `source`, in `state`.
    fn cue_box(label: &str, bbox: [f32; 4], source: Source, state: BoxState) -> LabelBox {
        LabelBox {
            label: label.into(),
            bbox,
            source,
            score: Some(0.8),
            state,
            origin: (source == Source::Model).then_some(Origin::Prediction),
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: AutoInfo::default(),
        }
    }

    fn det_at(label: &str, score: f32, bbox: [f32; 4]) -> Det {
        Det {
            label: label.into(),
            score,
            bbox,
        }
    }

    /// Frames of every need cue (see [`Cues`]; of the unreviewed ones only the truck is in the random
    /// pool, so the default view keeps enough slots of each kind): a parked car reviewed on 12
    /// frames of two days of `lot` (the spot of [`steer_of`]) and two unreviewed frames there; a
    /// class suggestion; auto boxes with and without a prediction; a visit with a gap on `trail`; a
    /// frame without a label file whose sidecar has a below-threshold box.
    fn need_frames(dir: &Path, rels: &mut Vec<String>) -> Cues {
        let reviewed = |boxes: Vec<LabelBox>| LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes,
            ..LabelFile::default()
        };
        let pending = |boxes: Vec<LabelBox>| LabelFile {
            boxes,
            ..LabelFile::default()
        };
        let none = |_: &mut Record| {};
        for i in 0..12u32 {
            let date = if i < 6 { "2026-10-20" } else { "2026-10-21" };
            let rel = format!("day/lot/{date}/20261021T{:06}000Z_lot{i}.jpg", 800 + i);
            let car = cue_box("car", PARKED, Source::Model, BoxState::Accepted);
            let time = format!("{date}T{:02}:00:00Z", 1 + i);
            rels.push(put_cue(dir, &rel, &time, &none, Some(&reviewed(vec![car]))));
        }
        let parked = put_cue(
            dir,
            "day/lot/2026-10-22/20261022T010000000Z_parked.jpg",
            "2026-10-22T01:00:00Z",
            &|r| r.predictions = vec![det_at("car", 0.9, PARKED)],
            Some(&pending(vec![cue_box(
                "car",
                PARKED,
                Source::Model,
                BoxState::Pending,
            )])),
        );
        let truck = put_cue(
            dir,
            "day/lot/2026-10-22/20261022T050000000Z_truck.jpg",
            "2026-10-22T05:00:00Z",
            &none,
            Some(&pending(vec![cue_box(
                "truck",
                [400.0, 300.0, 520.0, 400.0],
                Source::Model,
                BoxState::Pending,
            )])),
        );
        let mut dog = cue_box(
            "dog",
            [100.0, 100.0, 200.0, 200.0],
            Source::Model,
            BoxState::Pending,
        );
        dog.auto.auto_label = Some("person".into());
        dog.auto.auto_score = Some(0.7);
        dog.auto.triage = Some(Triage::Review);
        dog.auto.labelers.insert("gdino".into(), 0.7);
        let suggested = put_cue(
            dir,
            "night/yard2/2026-10-21/20261021T020000000Z_suggestion.jpg",
            "2026-10-21T02:00:00Z",
            &none,
            Some(&pending(vec![dog])),
        );
        let mut found = cue_box(
            "person",
            [300.0, 100.0, 340.0, 200.0],
            Source::Auto,
            BoxState::Pending,
        );
        // Two labelers: strong, so a miss of it doubles (MISSED_MIN_E).
        found.auto.labelers.insert("rfdetr".into(), 0.6);
        found.auto.labelers.insert("gdino".into(), 0.5);
        found.score = Some(0.6);
        let seen = put_cue(
            dir,
            "night/porch2/2026-10-21/20261021T020000000Z_seen.jpg",
            "2026-10-21T02:00:00Z",
            &none,
            Some(&pending(vec![
                found.clone(),
                cue_box(
                    "person",
                    [302.0, 100.0, 340.0, 200.0],
                    Source::Model,
                    BoxState::Pending,
                ),
            ])),
        );
        let lost = put_cue(
            dir,
            "night/porch2/2026-10-21/20261021T030000000Z_unseen.jpg",
            "2026-10-21T03:00:00Z",
            &none,
            Some(&pending(vec![LabelBox {
                bbox: [500.0, 100.0, 540.0, 200.0],
                ..found
            }])),
        );
        let dog_at = |x: f32| {
            cue_box(
                "dog",
                [x, 100.0, x + 50.0, 150.0],
                Source::Auto,
                BoxState::Accepted,
            )
        };
        rels.push(put_cue(
            dir,
            "night/trail/2026-10-21/20261021T010000000Z_t0.jpg",
            "2026-10-21T01:00:00Z",
            &none,
            Some(&reviewed(vec![dog_at(100.0)])),
        ));
        let gap = put_cue(
            dir,
            "night/trail/2026-10-21/20261021T010010000Z_t1.jpg",
            "2026-10-21T01:00:10Z",
            &none,
            Some(&pending(Vec::new())),
        );
        rels.push(put_cue(
            dir,
            "night/trail/2026-10-21/20261021T010020000Z_t2.jpg",
            "2026-10-21T01:00:20Z",
            &none,
            Some(&reviewed(vec![dog_at(200.0)])),
        ));
        let bare = put_cue(
            dir,
            "ir/shed/2026-10-21/20261021T040000000Z_unlabelled.jpg",
            "2026-10-21T04:00:00Z",
            &|r| r.below_threshold = vec![det_at("person", 0.4, [10.0, 10.0, 60.0, 120.0])],
            None,
        );
        let cues = Cues {
            parked,
            truck,
            suggested,
            seen,
            lost,
            gap,
            bare,
        };
        rels.extend(
            [
                &cues.parked,
                &cues.truck,
                &cues.suggested,
                &cues.seen,
                &cues.lost,
                &cues.gap,
                &cues.bare,
            ]
            .map(String::clone),
        );
        cues
    }

    /// The listed held-out day of [`heldout_frames`] (no hash split holds it out), a day the hash
    /// split holds out, and a training day, all of camera `hold`.
    const LISTED_DAY: &str = "2026-10-24";
    const HASHED_DAY: &str = "2026-09-19";
    const TRAIN_DAY: &str = "2026-10-25";

    /// Unreviewed frames of [`heldout_frames`].
    struct HeldCues {
        /// A person on the hashed day, its cell (hold, person, night) at the held-out floor.
        held_full: String,
        /// A person on the training day of that cell.
        train_full: String,
        /// A car on the listed day, its cell short of the floor; and one on the training day.
        held_short: String,
        train_short: String,
    }

    /// Held-out days of camera `hold` at night: 12 reviewed persons on [`LISTED_DAY`] and 9 on
    /// [`HASHED_DAY`] (21 held-out boxes: the floor crossed), 2 reviewed cars on the listed day
    /// (short of it), and unreviewed persons and cars on both kinds of day.
    fn heldout_frames(dir: &Path, rels: &mut Vec<String>) -> HeldCues {
        use crate::collect::labels::export::{DEFAULT_HOLDOUT_FRACTION, hash_heldout};
        let frac = f64::from(DEFAULT_HOLDOUT_FRACTION);
        assert!(hash_heldout("hold", HASHED_DAY, frac));
        assert!(!hash_heldout("hold", LISTED_DAY, frac) && !hash_heldout("hold", TRAIN_DAY, frac));
        let none = |_: &mut Record| {};
        let person = |x: f32| {
            cue_box(
                "person",
                [x, 100.0, x + 40.0, 200.0],
                Source::Model,
                BoxState::Accepted,
            )
        };
        let car = cue_box(
            "car",
            [300.0, 200.0, 420.0, 280.0],
            Source::Model,
            BoxState::Accepted,
        );
        let reviewed = |boxes: Vec<LabelBox>| LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-26T00:00:00Z".into()),
            boxes,
            ..LabelFile::default()
        };
        let pending = |b: LabelBox| LabelFile {
            boxes: vec![LabelBox {
                state: BoxState::Pending,
                ..b
            }],
            ..LabelFile::default()
        };
        let mut put = |date: &str, hour: u32, tag: &str, labels: &LabelFile| {
            let compact = date.replace('-', "");
            let rel = format!("night/hold/{date}/{compact}T{hour:02}0000000Z_{tag}.jpg");
            let time = format!("{date}T{hour:02}:00:00Z");
            let rel = put_cue(dir, &rel, &time, &none, Some(labels));
            rels.push(rel.clone());
            rel
        };
        for i in 0..12u32 {
            put(
                LISTED_DAY,
                i,
                &format!("p{i}"),
                &reviewed(vec![person(10.0 * i as f32)]),
            );
        }
        for i in 0..9u32 {
            put(
                HASHED_DAY,
                i,
                &format!("p{i}"),
                &reviewed(vec![person(10.0 * i as f32)]),
            );
        }
        for i in 12..14u32 {
            put(
                LISTED_DAY,
                i,
                &format!("c{i}"),
                &reviewed(vec![car.clone()]),
            );
        }
        HeldCues {
            held_full: put(HASHED_DAY, 20, "open", &pending(person(500.0))),
            train_full: put(TRAIN_DAY, 20, "open", &pending(person(500.0))),
            held_short: put(LISTED_DAY, 21, "car", &pending(car.clone())),
            train_short: put(TRAIN_DAY, 21, "car", &pending(car.clone())),
        }
    }

    /// The steered Recommended order sees both splits of [`heldout_frames`]: the listed and the
    /// hashed days held out, the person cell past its floor (its training day raised), the car cell
    /// short (its held-out day raised); a steer without the list holds out the hashed day alone,
    /// and none without held-out steering.
    fn covers_heldout(dir: &Path, steer: &Arc<Steer>, cues: &HeldCues) {
        let need_in = |s: &Arc<Steer>, rel: &str| {
            queue::build(dir, &steered(recommended_all(), s))
                .items
                .into_iter()
                .find(|i| i.frame == rel)
                .and_then(|i| i.uncertainty.need)
                .unwrap_or_else(|| panic!("no need for {rel}"))
        };
        let n = need_in(steer, &cues.held_full);
        assert!(n.heldout_day && !n.heldout_gain, "{n:?}");
        assert_eq!((n.heldout_boxes, n.heldout_floor), (Some(21.0), Some(20)));
        let n = need_in(steer, &cues.train_full);
        assert!(!n.heldout_day && n.heldout_gain, "{n:?}");
        let n = need_in(steer, &cues.held_short);
        assert!(n.heldout_day && n.heldout_gain, "{n:?}");
        assert_eq!(n.heldout_boxes, Some(2.0));
        let n = need_in(steer, &cues.train_short);
        assert!(!n.heldout_day && !n.heldout_gain, "{n:?}");
        // Without the listed day: 9 held-out persons, so the held-out person is raised now; the
        // listed day's car trains.
        let unlisted = Arc::new(Steer {
            heldout_listed: Some(Arc::default()),
            ..(**steer).clone()
        });
        let n = need_in(&unlisted, &cues.held_full);
        assert!(n.heldout_day && n.heldout_gain, "{n:?}");
        assert_eq!(n.heldout_boxes, Some(9.0));
        assert!(!need_in(&unlisted, &cues.held_short).heldout_day);
        // Without held-out steering: no held-out day, nothing shown.
        let off = Arc::new(Steer {
            heldout_listed: None,
            ..(**steer).clone()
        });
        let n = need_in(&off, &cues.held_full);
        assert!(
            !n.heldout_day && !n.heldout_gain && n.heldout_boxes.is_none(),
            "{n:?}"
        );
    }

    /// The steer of [`need_frames`]' folder: the parked spot of `lot` (as the server's table makes
    /// it, from the reviewed frames), a recall table of a run without trucks, in which dog is
    /// `trail`'s lowest class, and the listed held-out day of [`heldout_frames`].
    fn steer_of(dir: &Path) -> Steer {
        let (classes, hidden) = wanted_a();
        let w = Wanted {
            classes: &classes,
            hidden: &hidden,
        };
        let frames = export::reviewed_frames_filtered(
            dir,
            &classes,
            &export::SplitConfig::default(),
            &export::ClassFilter::default(),
        )
        .frames;
        let spots = statics::Table::build(statics::observations(&frames, &w));
        assert!(
            spots.camera("lot").len() == 1,
            "the parked car is a spot: {spots:?}"
        );
        let run = Run {
            id: "run-7".into(),
            classes: ["person", "car", "dog", "motorcycle"]
                .map(String::from)
                .to_vec(),
            rename: BTreeMap::new(),
        };
        let cr = crate::benchmark::ClassRecall::new;
        let trail = [cr("person", 30, 3), cr("dog", 30, 15)];
        let night = Slice::new(
            run.clone(),
            &[cr("person", 40, 8), cr("dog", 30, 15), cr("car", 20, 2)],
            [("trail", &trail[..])],
        );
        let day = Slice::new(
            run.clone(),
            &[cr("person", 40, 4), cr("car", 50, 10)],
            [("lot", &[cr("car", 30, 6)][..])],
        );
        let overall = Slice::new(
            run,
            &[cr("person", 80, 12), cr("dog", 30, 15), cr("car", 70, 12)],
            [("trail", &trail[..]), ("lot", &[cr("car", 30, 6)][..])],
        );
        Steer {
            recall: Some(Arc::new(Measured {
                scenes: [("night".to_string(), night), ("day".to_string(), day)]
                    .into_iter()
                    .collect(),
                overall: Some(overall),
            })),
            spots: Arc::new(spots),
            heldout_listed: Some(Arc::new([format!("hold/{LISTED_DAY}")].into())),
        }
    }

    /// The Recommended order steered by `steer` sees every cue of [`need_frames`], and its scores
    /// differ: the comparison is of an order that means something.
    fn covers_need(dir: &Path, steer: &Arc<Steer>, cues: &Cues) {
        let built = queue::build(dir, &steered(recommended_all(), steer));
        let need_of = |rel: &str| {
            built
                .items
                .iter()
                .find(|i| i.frame == rel)
                .and_then(|i| i.uncertainty.need.clone())
                .unwrap_or_else(|| panic!("no need for {rel}"))
        };
        let parked = need_of(&cues.parked);
        assert!(
            parked.spot && parked.class.as_deref() == Some("car"),
            "{parked:?}"
        );
        let truck = need_of(&cues.truck);
        assert!(truck.model_lacks && truck.catch_up, "{truck:?}");
        let gap = need_of(&cues.gap);
        assert!(gap.gap && gap.class.as_deref() == Some("dog"), "{gap:?}");
        assert!(gap.expanded && gap.recall.is_some(), "{gap:?}");
        assert!(need_of(&cues.lost).missed);
        assert!(!need_of(&cues.seen).missed);
        // The reply's below-threshold person: a missed candidate (too weak to double).
        let bare = Frame::resolve(dir, &cues.bare).unwrap().record().unwrap();
        let (classes, hidden) = wanted_a();
        let w = Wanted {
            classes: &classes,
            hidden: &hidden,
        };
        assert!(
            need::of_reply(&bare, Some(&w))
                .iter()
                .any(|b| b.has(need::MISSED))
        );
        assert!(!need_of(&cues.bare).missed);
        // The suggestion is a missed candidate of its own class.
        let frame = Frame::resolve(dir, &cues.suggested).unwrap();
        let l = frame.labels().unwrap().unwrap();
        let boxes = need::of_file(&l, Some(&w));
        assert!(
            boxes.iter().any(|b| b.has(need::MISSED) && b.class == 0),
            "{boxes:?}"
        );
        // Without the steer: no spot, no recall.
        let plain = queue::build(dir, &recommended_all());
        let p = plain
            .items
            .iter()
            .find(|i| i.frame == cues.parked)
            .and_then(|i| i.uncertainty.need.clone())
            .unwrap();
        assert!(!p.spot && p.recall.is_none(), "{p:?}");
        assert!(parked.recall.is_some(), "{parked:?}");
        let scores: BTreeSet<u32> = built
            .items
            .iter()
            .filter_map(|i| i.uncertainty.need.as_ref().map(|n| n.visit_score))
            .collect();
        assert!(scores.len() > 20, "a trivial need order: {scores:?}");
        assert!(built.need.is_some() && built.balance.is_none());
    }

    /// The filters the comparison runs: every source x status x auto filter, and each other
    /// filter on its own, with `wanted`.
    /// The zone the grid's ranges are read in besides UTC: 7 hours behind in October.
    fn la() -> Zone {
        "America/Los_Angeles".parse().unwrap()
    }

    /// [`TimeRange::parse`], which must parse.
    fn range(
        df: Option<&str>,
        tf: Option<&str>,
        dt: Option<&str>,
        tt: Option<&str>,
        zone: Zone,
    ) -> TimeRange {
        TimeRange::parse(df, tf, dt, tt, zone).unwrap()
    }

    fn grid(wanted: &(Vec<String>, Vec<String>), steer: &Arc<Steer>) -> Vec<Filters> {
        let autos = [
            None,
            Some(AutoFilter::Review),
            Some(AutoFilter::Accept),
            Some(AutoFilter::Nothing),
            Some(AutoFilter::Never),
            Some(AutoFilter::Repeats),
            Some(AutoFilter::Overlaps),
            Some(AutoFilter::Both),
            Some(AutoFilter::Dismissed),
            Some(AutoFilter::Refine),
        ];
        let statuses = [
            StatusFilter::Is(Status::Unreviewed),
            StatusFilter::Is(Status::Reviewed),
            StatusFilter::Is(Status::Skipped),
            StatusFilter::Any,
        ];
        let base = Filters {
            wanted: Some(wanted.clone()),
            ..Filters::default()
        };
        let mut out = Vec::new();
        for source in [QueueSource::Queue, QueueSource::All] {
            for status in statuses {
                if source == QueueSource::Queue
                    && matches!(status, StatusFilter::Is(Status::Reviewed | Status::Skipped))
                {
                    continue;
                }
                for auto in autos {
                    out.push(Filters {
                        source,
                        status,
                        auto,
                        ..base.clone()
                    });
                }
            }
        }
        let all = Filters {
            source: QueueSource::All,
            status: StatusFilter::Any,
            ..base
        };
        for b in Bucket::ALL {
            out.push(Filters {
                bucket: Some(b),
                ..all.clone()
            });
        }
        for scene in SCENES {
            out.push(Filters {
                scene: Some(scene.into()),
                ..all.clone()
            });
        }
        for camera in ["gate", "elsewhere", "lost-camera", "nope"] {
            out.push(Filters {
                camera: Some(camera.into()),
                ..all.clone()
            });
        }
        for labels in [&["person"][..], &["car", "dog"], &["zzz"], &["plant"]] {
            out.push(Filters {
                label: labels.iter().map(|l| (*l).to_string()).collect(),
                ..all.clone()
            });
        }
        out.push(Filters {
            source: QueueSource::Queue,
            camera: Some("elsewhere".into()),
            scene: Some("day".into()),
            label: ["person".to_string()].into(),
            auto: Some(AutoFilter::Overlaps),
            ..all.clone()
        });
        for kind in REFINE_KINDS {
            out.push(Filters {
                auto: Some(AutoFilter::Refine),
                refine_kind: Some(kind),
                ..all.clone()
            });
        }
        out.push(Filters {
            status: StatusFilter::Is(Status::Unreviewed),
            camera: Some("gate".into()),
            auto: Some(AutoFilter::Refine),
            refine_kind: Some(refine::Kind::Verify),
            ..all.clone()
        });
        for by in ["class", "scene", "camera", "class,scene,camera"] {
            let balance = queue::Balance::parse(by).unwrap();
            out.push(Filters {
                balance,
                ..all.clone()
            });
            out.push(Filters {
                balance,
                source: QueueSource::Queue,
                status: StatusFilter::Is(Status::Unreviewed),
                ..all.clone()
            });
        }
        out.push(Filters {
            balance: queue::Balance::parse("class,scene").unwrap(),
            label: ["person".to_string()].into(),
            auto: Some(AutoFilter::Overlaps),
            ..all.clone()
        });
        // Time ranges, in explicit zones (never the process's): from alone, to alone, one day,
        // one Los Angeles day (most of `TIMES`, the 21st's first hours in UTC, are its evening of
        // the 20th, in folders of three days), hours to the To minute (`TIMES` has frames on
        // both sides of each bound), and one no frame is in; with the default source and status
        // too. And no range in Los Angeles (`dates` in its days).
        out.push(Filters {
            range: TimeRange::any_in(la()),
            ..all.clone()
        });
        let ranges = [
            range(Some("2026-10-21"), None, None, None, la()),
            range(None, None, Some("2026-10-21"), None, la()),
            range(
                Some("2026-10-21"),
                None,
                Some("2026-10-21"),
                None,
                Zone::Utc,
            ),
            range(Some("2026-10-20"), None, Some("2026-10-20"), None, la()),
            // 2026-10-21 00:00Z to 00:02Z, 00:02:00 itself out.
            range(
                Some("2026-10-20"),
                Some("17:00"),
                Some("2026-10-20"),
                Some("17:01"),
                la(),
            ),
            // To 03:00:59.999 in, 23:59:59 out.
            range(
                Some("2026-10-21"),
                Some("00:01"),
                Some("2026-10-21"),
                Some("03:00"),
                Zone::Utc,
            ),
            range(Some("2030-01-01"), None, Some("2030-12-31"), None, la()),
        ];
        for r in ranges {
            out.push(Filters {
                range: r,
                ..all.clone()
            });
            out.push(Filters {
                range: r,
                source: QueueSource::Queue,
                status: StatusFilter::Is(Status::Unreviewed),
                ..all.clone()
            });
        }
        let to_21 = range(None, None, Some("2026-10-21"), Some("12:00"), la());
        out.push(Filters {
            range: to_21,
            camera: Some("gate".into()),
            label: ["person".to_string()].into(),
            ..all.clone()
        });
        out.push(Filters {
            range: to_21,
            balance: queue::Balance::parse("class,scene,camera").unwrap(),
            ..all.clone()
        });
        // The time orders: every source x status, with an auto filter (which narrows only),
        // with a range, with other filters.
        for order in [Order::Newest, Order::Oldest] {
            for source in [QueueSource::Queue, QueueSource::All] {
                for status in statuses {
                    out.push(Filters {
                        order,
                        source,
                        status,
                        ..all.clone()
                    });
                }
            }
            for auto in [AutoFilter::Review, AutoFilter::Overlaps, AutoFilter::Refine] {
                out.push(Filters {
                    order,
                    auto: Some(auto),
                    ..all.clone()
                });
            }
            out.push(Filters {
                order,
                range: range(Some("2026-10-20"), Some("17:00"), None, None, la()),
                ..all.clone()
            });
            out.push(Filters {
                order,
                camera: Some("elsewhere".into()),
                scene: Some("day".into()),
                ..all.clone()
            });
        }
        // The Recommended order: every source x status, and with each other filter, steered; and
        // the default view without a steer.
        let recommended = Filters {
            order: Order::Recommended,
            steer: Some(steer.clone()),
            ..all.clone()
        };
        out.push(Filters {
            order: Order::Recommended,
            steer: None,
            source: QueueSource::Queue,
            status: StatusFilter::Is(Status::Unreviewed),
            ..all.clone()
        });
        for source in [QueueSource::Queue, QueueSource::All] {
            for status in statuses {
                out.push(Filters {
                    source,
                    status,
                    ..recommended.clone()
                });
            }
        }
        for camera in ["street", "gate", "elsewhere"] {
            out.push(Filters {
                camera: Some(camera.into()),
                status: StatusFilter::Is(Status::Unreviewed),
                ..recommended.clone()
            });
        }
        for labels in [&["person"][..], &["car", "dog"]] {
            out.push(Filters {
                label: labels.iter().map(|l| (*l).to_string()).collect(),
                ..recommended.clone()
            });
        }
        for b in [Bucket::Positive, Bucket::Empty, Bucket::NearThreshold] {
            out.push(Filters {
                bucket: Some(b),
                source: QueueSource::Queue,
                status: StatusFilter::Is(Status::Unreviewed),
                ..recommended.clone()
            });
        }
        out.push(Filters {
            scene: Some("night".into()),
            ..recommended.clone()
        });
        // The Recommended order in a window of time (no random slots there), steered and not:
        // the need tallies of another window must not be served ([`super::super::query`]'s
        // cache key).
        for r in [
            range(Some("2026-10-21"), None, None, None, la()),
            range(None, None, Some("2026-10-21"), None, Zone::Utc),
            range(
                Some("2026-10-22"),
                None,
                Some("2026-10-22"),
                None,
                Zone::Utc,
            ),
            range(
                Some("2026-10-21"),
                Some("18:00"),
                Some("2026-10-21"),
                Some("22:00"),
                la(),
            ),
        ] {
            out.push(Filters {
                range: r,
                ..recommended.clone()
            });
            out.push(Filters {
                range: r,
                steer: None,
                source: QueueSource::Queue,
                status: StatusFilter::Is(Status::Unreviewed),
                ..recommended.clone()
            });
        }
        out
    }

    /// The Recommended order of `all_any`, and of what the Review tab opens on by default.
    fn recommended_all() -> Filters {
        Filters {
            order: Order::Recommended,
            ..all_any()
        }
    }

    fn recommended_default() -> Filters {
        Filters {
            order: Order::Recommended,
            wanted: Some(wanted_a()),
            ..Filters::default()
        }
    }

    /// `f` steered by `steer`.
    fn steered(f: Filters, steer: &Arc<Steer>) -> Filters {
        Filters {
            steer: Some(steer.clone()),
            ..f
        }
    }

    /// Every filter's whole order: `all_any` balanced by everything.
    fn balance_all() -> Filters {
        Filters {
            balance: queue::Balance::parse("class,scene,camera").unwrap(),
            ..all_any()
        }
    }

    const REFINE_KINDS: [refine::Kind; 4] = [
        refine::Kind::Add,
        refine::Kind::Tighten,
        refine::Kind::Relabel,
        refine::Kind::Verify,
    ];

    fn json(a: &Answer) -> serde_json::Value {
        serde_json::to_value(a).unwrap()
    }

    /// The index's answer, which must be complete.
    fn from_index(dir: &Path, f: &Filters, after: Option<&str>) -> Answer {
        from_index_then(dir, f, after, None)
    }

    /// [`from_index`] with a `then`.
    fn from_index_then(dir: &Path, f: &Filters, after: Option<&str>, then: Option<&str>) -> Answer {
        let a = super::super::answer(dir, f, after, then).expect("the folder is indexed");
        assert_eq!(
            a.indexing, None,
            "{f:?}: a forced answer waits for the build"
        );
        a
    }

    /// For every filter of `grid(wanted)` and several `after`s, and `then`s with an `after` that
    /// is listed, not listed or absent, the index answers what the walk does, compared whole.
    /// `rels`: frames to try as `after` and `then` too.
    fn same_answers(
        dir: &Path,
        wanted: &(Vec<String>, Vec<String>),
        steer: &Arc<Steer>,
        rels: &[String],
        round: &str,
    ) {
        let filters = grid(wanted, steer);
        // The walks are the slow part: on threads, as the route's queries come.
        crate::parallel::map_all(filters.len(), 8, &|i| {
            let f = &filters[i];
            let built = queue::build_every_folder(dir, f);
            folder_skip_keeps_sane_frames(dir, f, &built);
            let damaged = layout::damaged_lines(dir, f.source == QueueSource::All);
            let listed: Vec<&str> = built.items.iter().map(|i| i.frame.as_str()).collect();
            let mut afters: Vec<Option<String>> = vec![None, Some("junk".into())];
            for at in [
                0,
                1,
                listed.len() / 2,
                listed.len().saturating_sub(2),
                listed.len().saturating_sub(1),
            ] {
                afters.extend(listed.get(at).map(|r| Some((*r).to_string())));
            }
            // Frames not listed: of other filters, gone, unreadable.
            let unlisted: Vec<String> = rels
                .iter()
                .filter(|r| !listed.contains(&r.as_str()))
                .take(2)
                .cloned()
                .collect();
            afters.extend(unlisted.iter().map(|r| Some(r.clone())));
            afters.dedup();
            let mut asks: Vec<(Option<String>, Option<String>)> =
                afters.into_iter().map(|a| (a, None)).collect();
            // `then`: listed (first, middle, last), not listed, junk; after nothing, a frame
            // not listed (a save took it out) and a listed one (which wins).
            let mut thens: Vec<String> = [0, listed.len() / 2, listed.len().saturating_sub(1)]
                .iter()
                .filter_map(|at| listed.get(*at).map(|r| (*r).to_string()))
                .collect();
            thens.extend(unlisted.first().cloned());
            thens.push("junk".into());
            thens.dedup();
            let mut then_afters: Vec<Option<String>> = vec![None, Some("junk".into())];
            then_afters.extend(unlisted.last().map(|r| Some(r.clone())));
            then_afters.extend(listed.get(1).map(|r| Some((*r).to_string())));
            for after in &then_afters {
                for then in &thens {
                    asks.push((after.clone(), Some(then.clone())));
                }
            }
            for (after, then) in asks {
                let want = Answer::of(built.clone(), damaged, after.as_deref(), then.as_deref());
                let got = from_index_then(dir, f, after.as_deref(), then.as_deref());
                assert_eq!(
                    json(&got),
                    json(&want),
                    "{round}: {f:?} after {after:?} then {then:?}"
                );
            }
        });
    }

    /// [`queue::build`]'s folder skip ([`TimeRange::may_hold_folder`]) against `every`, the walk of
    /// every folder for `f`: it lists only frames `every` lists, and every one of them whose time
    /// a collector in some zone (UTC-12 to UTC+14) would file in its folder. This fixture also
    /// has frames days from their folder's day (not what a collector writes), which the skip may
    /// leave out; with them out, the Recommended order's events and needs may differ, so the
    /// frames are compared as sets.
    fn folder_skip_keeps_sane_frames(dir: &Path, f: &Filters, every: &queue::Queue) {
        let ranged = queue::build(dir, f);
        let frames = |q: &queue::Queue| -> BTreeSet<String> {
            q.items.iter().map(|i| i.frame.clone()).collect()
        };
        let (all, kept) = (frames(every), frames(&ranged));
        assert!(kept.is_subset(&all), "{f:?}");
        if f.range.is_any() {
            assert_eq!(ranged, *every, "no range, no skip: {f:?}");
            return;
        }
        for i in &every.items {
            let date = layout::parse_rel(&i.frame).unwrap().date;
            let start = chrono::NaiveDate::parse_from_str(&date, "%Y-%m-%d")
                .unwrap()
                .and_time(chrono::NaiveTime::MIN)
                .and_utc()
                .timestamp_millis();
            let sane = recommend::event_ms(&i.timestamp)
                .is_some_and(|ms| (start - 14 * 3_600_000..start + 36 * 3_600_000).contains(&ms));
            if sane {
                assert!(kept.contains(&i.frame), "{f:?}: {} dropped", i.frame);
            }
        }
    }

    /// The folder holds what the comparison is meant to cover: every auto filter lists frames,
    /// there are unreadable frames, gone frames whose camera still counts, ties only the path
    /// breaks, queued and unqueued frames, every status, notes and frames of several pages.
    fn covers_every_case(dir: &Path, chain: &[String]) {
        covers_events(dir, chain);
        let all = all_any();
        let built = queue::build(dir, &all);
        assert!(built.items.len() > 60, "{}", built.items.len());
        assert!(built.unreadable >= 3, "{}", built.unreadable);
        assert!(built.cameras.iter().any(|c| c == "lost-camera"));
        assert!(built.cameras.iter().any(|c| c == "elsewhere"));
        for status in [Status::Unreviewed, Status::Reviewed, Status::Skipped] {
            assert!(built.items.iter().any(|i| i.status == status), "{status:?}");
        }
        assert!(built.items.iter().any(|i| i.queued) && built.items.iter().any(|i| !i.queued));
        assert!(built.items.iter().any(|i| i.uncertainty.relabel.is_some()));
        assert!(built.items.iter().any(|i| i.uncertainty.likely_boxes > 0));
        assert!(built.items.iter().any(|i| i.uncertainty.repeats_only));
        assert!(built.items.iter().any(|i| i.uncertainty.disagreement));
        assert!(built.items.iter().any(|i| i.uncertainty.margin.is_none()));
        assert!(built.counts.rejected_boxes > 0 && built.counts.empty_confirmed > 0);
        assert!(
            built.counts.audit_accepted > 0 && built.counts.audit_rejected > 0,
            "{:?}",
            built.counts
        );
        assert!(!built.counts.per_class.is_empty());
        let ties = built.items.windows(2).any(|w| {
            w[0].uncertainty.key() == w[1].uncertainty.key() && w[0].timestamp == w[1].timestamp
        });
        assert!(ties, "no tie for the path to break");
        // The time ranges of the grid narrow (each end alone, and the hours to a To minute, keep
        // some frames and drop others), and the time orders are orders of their own, with time
        // ties for the path to break.
        let days = built.dates.clone().expect("a span of days");
        assert!(days.first < days.last, "{days:?}");
        let in_la = queue::build(
            dir,
            &Filters {
                range: TimeRange::any_in(la()),
                ..all.clone()
            },
        );
        assert_ne!(in_la.dates, built.dates, "the span is of days in the zone");
        for r in [
            range(Some("2026-10-21"), None, None, None, la()),
            range(None, None, Some("2026-10-21"), None, la()),
            range(
                Some("2026-10-20"),
                Some("17:00"),
                Some("2026-10-20"),
                Some("17:01"),
                la(),
            ),
            range(
                Some("2026-10-21"),
                Some("00:01"),
                Some("2026-10-21"),
                Some("03:00"),
                Zone::Utc,
            ),
        ] {
            let f = Filters {
                range: r,
                ..all.clone()
            };
            let n = queue::build(dir, &f).items.len();
            assert!(n > 0 && n < built.items.len(), "{r:?}: {n}");
        }
        // A frame whose folder is not its day in Los Angeles (one a collector in some zone would
        // file there, so `queue::build`'s folder skip keeps it): its day there keeps it, its
        // folder's day does not.
        let la_day = |ts: &str| {
            let ms = recommend::event_ms(ts)?;
            chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ms).map(|t| la().display_date(t))
        };
        let moved = built
            .items
            .iter()
            .find(|i| {
                let folder = layout::parse_rel(&i.frame).unwrap().date;
                let sane = range(Some(&folder), None, Some(&folder), None, Zone::Utc);
                // In the folder's UTC day: any zone's day of that folder holds it.
                la_day(&i.timestamp).is_some_and(|d| d != folder) && sane.keeps(&i.timestamp)
            })
            .expect("a frame whose folder is another day");
        let one_day = |d: &str| {
            let f = Filters {
                range: range(Some(d), None, Some(d), None, la()),
                ..all.clone()
            };
            queue::build(dir, &f)
                .items
                .iter()
                .any(|i| i.frame == moved.frame)
        };
        assert!(one_day(&la_day(&moved.timestamp).unwrap()));
        assert!(!one_day(&layout::parse_rel(&moved.frame).unwrap().date));
        // A frame whose time does not parse is in without a range and out under any.
        let unparsed = built
            .items
            .iter()
            .find(|i| recommend::event_ms(&i.timestamp).is_none())
            .expect("a frame whose time does not parse");
        let far = Filters {
            range: range(Some("1970-01-02"), None, None, None, Zone::Utc),
            ..all.clone()
        };
        assert!(
            !queue::build(dir, &far)
                .items
                .iter()
                .any(|i| i.frame == unparsed.frame)
        );
        let newest = queue::build(
            dir,
            &Filters {
                order: Order::Newest,
                ..all.clone()
            },
        );
        assert!(
            newest
                .items
                .windows(2)
                .all(|w| w[0].timestamp >= w[1].timestamp)
        );
        assert!(
            newest
                .items
                .windows(2)
                .any(|w| w[0].timestamp == w[1].timestamp)
        );
        let frames = |q: &queue::Queue| q.items.iter().map(|i| i.frame.clone()).collect::<Vec<_>>();
        assert_ne!(
            frames(&newest),
            frames(&built),
            "newest is the uncertainty order"
        );
        for auto in [
            AutoFilter::Review,
            AutoFilter::Accept,
            AutoFilter::Nothing,
            AutoFilter::Never,
            AutoFilter::Repeats,
            AutoFilter::Overlaps,
            AutoFilter::Both,
            AutoFilter::Dismissed,
            AutoFilter::Refine,
        ] {
            let f = Filters {
                auto: Some(auto),
                ..all.clone()
            };
            let items = queue::build(dir, &f).items;
            assert!(!items.is_empty(), "nothing for auto={auto:?}");
            if auto == AutoFilter::Overlaps {
                assert!(items.iter().any(|i| i.uncertainty.overlap_strength > 0));
            }
            if auto == AutoFilter::Both {
                assert!(items.iter().any(|i| i.uncertainty.agreed_boxes > 1));
            }
            if auto == AutoFilter::Refine {
                assert!(items.iter().all(|i| i.uncertainty.refine_open > 0));
                assert!(items.iter().any(|i| i.uncertainty.refine_open > 1));
                // Unreviewed, reviewed and skipped-but-stale frames: a skipped one is never listed.
                assert!(items.iter().any(|i| i.status == Status::Unreviewed));
                assert!(items.iter().all(|i| i.status != Status::Skipped));
                // Strength ties for the path to break.
                assert!(
                    items.windows(2).any(|w| {
                        w[0].uncertainty.refine_strength == w[1].uncertainty.refine_strength
                    }),
                    "{:?}",
                    items
                        .iter()
                        .map(|i| (&i.frame, i.uncertainty.refine_strength))
                        .collect::<Vec<_>>()
                );
            }
        }
        for kind in REFINE_KINDS {
            let f = Filters {
                auto: Some(AutoFilter::Refine),
                refine_kind: Some(kind),
                ..all.clone()
            };
            assert!(
                queue::build(dir, &f).items.len() >= 2,
                "too few for refine_kind={kind:?}"
            );
        }
        assert!(layout::damaged_lines(dir, true) >= 2);
    }

    /// The folder holds what the Recommended order is about: imported frames and frames with no
    /// time (events of their own), a day folder with several events of chained frames, an event
    /// the span cap ends ([`event_frames`]), decided frames that raise the rank of their event's
    /// listed ones, and ties of key and time.
    fn covers_events(dir: &Path, chain: &[String]) {
        let built = queue::build(dir, &recommended_all());
        let items = &built.items;
        assert!(items.iter().all(|i| i.event_rank.is_some()));
        assert!(items.iter().any(|i| i.model == recommend::IMPORT_MODEL));
        assert!(
            items
                .iter()
                .any(|i| recommend::event_ms(&i.timestamp).is_none())
        );
        // A day folder with two or more events of frames that chain.
        let mut firsts: BTreeMap<&str, usize> = BTreeMap::new();
        for i in items {
            if i.event_rank == Some(0)
                && i.model != recommend::IMPORT_MODEL
                && recommend::event_ms(&i.timestamp).is_some()
            {
                *firsts.entry(queue::day_of(&i.frame)).or_default() += 1;
            }
        }
        assert!(
            firsts
                .iter()
                .any(|(day, n)| *n >= 2 && !day.contains("street")),
            "{firsts:?}"
        );
        // Every frame of the chain is listed: 13 in the first event, the 14th alone.
        let rank = |items: &[queue::Item], rel: &str| {
            items
                .iter()
                .find(|i| i.frame == rel)
                .and_then(|i| i.event_rank)
        };
        let ranks: Vec<u32> = chain.iter().filter_map(|r| rank(items, r)).collect();
        assert_eq!(ranks.len(), 14);
        assert_eq!(ranks[13], 0, "the span cap starts an event: {ranks:?}");
        // The two frames of an imported video (2 and 9) are in the event: one rank each.
        let mut first_event = ranks[..13].to_vec();
        first_event.sort_unstable();
        assert_eq!(first_event, (0..13).collect::<Vec<u32>>(), "{ranks:?}");
        for at in [2, 9] {
            let item = items.iter().find(|i| i.frame == chain[at]).unwrap();
            assert_eq!(item.model, recommend::IMPORT_MODEL);
        }
        // Imports with no time within their source amid the chain: alone, rank 0.
        for name in ["img0", "img1", "vid", "bare"] {
            let item = items
                .iter()
                .find(|i| i.frame.ends_with(&format!("_{name}.jpg")))
                .unwrap();
            assert_eq!(item.model, recommend::IMPORT_MODEL);
            assert_eq!(item.event_rank, Some(0), "{name}");
        }
        // Both kinds of import, with a real time and alone, also among the made-up frames.
        let imports = |alone: bool| {
            items
                .iter()
                .filter(|i| {
                    i.model == recommend::IMPORT_MODEL && !i.frame.contains("street/2026-10-21/")
                })
                .filter_map(|i| Frame::resolve(dir, &i.frame)?.record().ok())
                .filter(|rec| recommend::own_event(rec) == alone)
                .count()
        };
        let (timed, alone) = (imports(false), imports(true));
        assert!(
            timed > 0 && alone > 0,
            "imports timed {timed}, alone {alone}"
        );
        // Unreviewed only: the three decided frames of the first event come before its others.
        let unreviewed = queue::build(
            dir,
            &Filters {
                status: StatusFilter::Is(Status::Unreviewed),
                ..recommended_all()
            },
        );
        let first: Vec<u32> = chain[..13]
            .iter()
            .filter_map(|r| rank(&unreviewed.items, r))
            .collect();
        assert_eq!(first.len(), 10, "{first:?}");
        assert_eq!(first.iter().min(), Some(&3), "{first:?}");
        assert_eq!(rank(&unreviewed.items, &chain[13]), Some(0));
        covers_random_slots(dir);
        // Ties of the whole key and the time, which only the path breaks.
        // The key at the frame's rank: its band is its need after the visit divisor.
        let keys: Vec<recommend::Key> = items
            .iter()
            .map(|i| {
                let at_rank = recommend::Visit {
                    score: i.uncertainty.need.as_ref().map_or(0, |n| n.visit_score),
                    expanded: false,
                };
                recommend::key(&i.uncertainty, at_rank)
            })
            .collect();
        assert!(
            items
                .windows(2)
                .zip(keys.windows(2))
                .any(|(w, k)| k[0] == k[1] && w[0].timestamp == w[1].timestamp),
            "no tie for the path to break"
        );
    }

    /// The default view has random slots, and the folder gives it some: pool frames alone, never
    /// a reopened one, each in its slot until a side runs out. Any other view has none.
    fn covers_random_slots(dir: &Path) {
        let unreviewed_all = Filters {
            status: StatusFilter::Is(Status::Unreviewed),
            ..recommended_all()
        };
        for f in [recommended_default(), unreviewed_all] {
            assert!(recommend::random_slots(&f), "{f:?}");
            let built = queue::build(dir, &f);
            let decided = built.counts.reviewed + built.counts.skipped;
            let pool = built.items.iter().filter(|i| i.random_pick).count();
            let rest = built.items.len() - pool;
            assert!(
                pool >= 3 && rest >= 3 * pool,
                "{pool} of {}",
                built.items.len()
            );
            let (mut used_pool, mut used_rest) = (0, 0);
            for (slot, item) in built.items.iter().enumerate() {
                assert_eq!(
                    item.random_pick,
                    recommend::in_pool(&item.frame) && item.uncertainty.relabel.is_none(),
                    "{}",
                    item.frame
                );
                if used_pool < pool && used_rest < rest {
                    let random = (decided + slot as u64) % recommend::RANDOM_EVERY
                        == recommend::RANDOM_EVERY - 1;
                    assert_eq!(item.random_pick, random, "slot {slot}, {decided} decided");
                }
                if item.random_pick {
                    used_pool += 1;
                } else {
                    used_rest += 1;
                }
            }
            // A reopened frame of the pool keeps its place first.
            assert!(
                built
                    .items
                    .iter()
                    .any(|i| i.uncertainty.relabel.is_some() && !i.random_pick),
            );
        }
        for f in [
            recommended_all(),
            Filters {
                camera: Some("gate".into()),
                ..recommended_default()
            },
            Filters {
                order: Order::Uncertain,
                ..recommended_default()
            },
        ] {
            assert!(!recommend::random_slots(&f), "{f:?}");
            let built = queue::build(dir, &f);
            assert!(!built.items.is_empty(), "{f:?}");
            assert!(built.items.iter().all(|i| !i.random_pick), "{f:?}");
        }
    }

    /// Next after next through the whole queue: the index's order is the walk's, ties included.
    fn same_order(dir: &Path, f: &Filters, round: &str) {
        let built = queue::build_every_folder(dir, f);
        let mut after: Option<String> = None;
        for (at, want) in built.items.iter().enumerate() {
            let got = from_index(dir, f, after.as_deref());
            let item = got
                .item
                .unwrap_or_else(|| panic!("{round}: nothing at {at}"));
            assert_eq!(item.frame, want.frame, "{round}: place {at} of {f:?}");
            assert_eq!(item.random_pick, want.random_pick, "{round}: place {at}");
            assert_eq!(got.position, Some(at + 1), "{round}");
            after = Some(item.frame);
        }
        let last = from_index(dir, f, after.as_deref());
        assert_eq!(last.wrapped, !built.items.is_empty(), "{round}: wraps");
    }

    /// Frames that exist now.
    fn existing(dir: &Path, rels: &[String]) -> Vec<String> {
        rels.iter()
            .filter(|r| Frame::resolve(dir, r).is_some())
            .cloned()
            .collect()
    }

    /// Writes through the real writers: label edits, new label files, the bulk actions, review
    /// lines, a new frame and retention.
    fn real_writes(
        dir: &Path,
        rng: &mut Rng,
        rels: &mut Vec<String>,
        wanted: &(Vec<String>, Vec<String>),
    ) {
        let live = existing(dir, rels);
        for _ in 0..12 {
            let rel = rng.pick(&live);
            let frame = Frame::resolve(dir, &rel).unwrap();
            let fresh = a_label_file(rng);
            let _ = super::super::super::update(&frame.labels, |old| {
                Ok(Some(match old {
                    Some(mut l) if !fresh.boxes.is_empty() => {
                        l.status = fresh.status;
                        l.boxes.extend(fresh.boxes);
                        l.disagreement = fresh.disagreement;
                        l
                    }
                    _ => fresh,
                }))
            });
        }
        let rel = rng.pick(&live);
        let frame = Frame::resolve(dir, &rel).unwrap();
        super::super::super::write(&frame.labels, &a_label_file(rng)).unwrap();
        let w = Wanted {
            classes: &wanted.0,
            hidden: &wanted.1,
        };
        refine_writes(dir, rng, &live, &w);
        let all = Filters {
            source: QueueSource::All,
            status: StatusFilter::Any,
            wanted: Some(wanted.clone()),
            ..Filters::default()
        };
        bulk::bulk_reject_below(dir, &all, 0.4, usize::MAX, false, &|_| true);
        bulk::bulk_reject_stacked(dir, &all, &w, usize::MAX, false, &|_| true);
        bulk::bulk_accept(
            dir,
            &all,
            &wanted.0,
            5,
            "2026-10-23T00:00:00Z",
            false,
            &|_| true,
        );
        let unqueued: Vec<String> = live
            .iter()
            .filter(|r| Frame::resolve(dir, r).is_some_and(|f| f.record().is_ok()))
            .filter(|r| {
                !layout::read_review(&dir.join(REVIEW_QUEUE_FILE))
                    .iter()
                    .any(|l| &l.frame == *r)
            })
            .take(3)
            .cloned()
            .collect();
        layout::append_review(dir, &unqueued).unwrap();
        // A new frame, in a day the rows have and in a new day, queued and labelled.
        for (i, date) in [(9001, "2026-10-21"), (9002, "2026-11-01")] {
            let rel = format!("night/gate/{date}/20261021T{i:06}000Z_f{i}.jpg");
            let r = layout::parse_rel(&rel).unwrap();
            let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
            std::fs::create_dir_all(&day).unwrap();
            let rec = sidecar(rng, "night", "gate", &r.stem);
            std::fs::write(day.join(format!("{}.jpg", r.stem)), b"x").unwrap();
            std::fs::write(
                day.join(format!("{}.json", r.stem)),
                serde_json::to_vec(&rec).unwrap(),
            )
            .unwrap();
            layout::append_review(dir, std::slice::from_ref(&rel)).unwrap();
            let frame = Frame::resolve(dir, &rel).unwrap();
            super::super::super::write(&frame.labels, &a_label_file(rng)).unwrap();
            rels.push(rel);
        }
        // Retention: the unprotected frames go, through `unless_protected` and `rewrite_index`.
        crate::retention::prune_dataset(dir, 0, 1).unwrap();
    }

    /// What the dataset check and a reviewer do to suggestions, through the label writer: a check
    /// writes some (only `refine` changes), a reviewer dismisses one, accepts one (a box changes,
    /// or a verify is answered) and a rerun takes the unanswered ones away.
    fn refine_writes(dir: &Path, rng: &mut Rng, live: &[String], w: &Wanted<'_>) {
        let kinds = [
            refine::Kind::Add,
            refine::Kind::Tighten,
            refine::Kind::Relabel,
            refine::Kind::Verify,
        ];
        let labelled: Vec<Frame> = live
            .iter()
            .filter_map(|r| Frame::resolve(dir, r))
            .filter(|f| f.labels().is_ok_and(|l| l.is_some()))
            .collect();
        for (n, frame) in labelled.iter().take(16).enumerate() {
            let found = {
                let l = frame.labels().unwrap().unwrap();
                suggestions_for(rng, &l.boxes)
                    .into_iter()
                    .map(|s| refine::Suggestion { answer: None, ..s })
                    .collect::<Vec<_>>()
            };
            let _ = super::super::super::update(&frame.labels, |old| {
                let Some(mut l) = old else { return Ok(None) };
                let before = l.clone();
                match n % 4 {
                    // A check writes what it found.
                    0 | 1 => {
                        if !refine::apply(&mut l, found, &kinds).changed() {
                            return Ok(None);
                        }
                    }
                    // A reviewer answers no.
                    2 => {
                        let Some(i) = refine::live(&l, Some(w)).first().map(|x| x.index) else {
                            return Ok(None);
                        };
                        assert!(refine::dismiss(&mut l, i));
                    }
                    // A reviewer answers yes.
                    _ => {
                        let Some(i) = refine::live(&l, Some(w)).last().map(|x| x.index) else {
                            return Ok(None);
                        };
                        assert!(refine::accept(&mut l, i, Some(w)));
                    }
                }
                assert_ne!(l, before);
                Ok(Some(l))
            });
        }
        // A rerun that finds nothing: the unanswered suggestions go, the answered ones stay.
        for frame in labelled.iter().skip(16).take(4) {
            let _ = super::super::super::update(&frame.labels, |old| {
                let Some(mut l) = old else { return Ok(None) };
                Ok(refine::apply(&mut l, Vec::new(), &kinds)
                    .changed()
                    .then_some(l))
            });
        }
    }

    /// Edits no writer of this process tells the index about: they show after a scan.
    fn direct_edits(dir: &Path, rng: &mut Rng, rels: &mut Vec<String>) {
        let live = existing(dir, rels);
        // A label file replaced by a rename, as another process writes them.
        for _ in 0..4 {
            let rel = rng.pick(&live);
            let frame = Frame::resolve(dir, &rel).unwrap();
            let tmp = frame.labels.with_extension("tmp");
            std::fs::write(&tmp, serde_json::to_vec(&a_label_file(rng)).unwrap()).unwrap();
            std::fs::rename(&tmp, &frame.labels).unwrap();
        }
        // A frame deleted by hand, and a new one the collector wrote (index line appended).
        let gone = rng.pick(&live);
        let frame = Frame::resolve(dir, &gone).unwrap();
        std::fs::remove_file(&frame.jpg).unwrap();
        let rel = "day/yard/2026-10-20/20261021T009100000Z_f9100.jpg".to_string();
        let r = layout::parse_rel(&rel).unwrap();
        let day = dir.join(&r.scene).join(&r.camera).join(&r.date);
        std::fs::create_dir_all(&day).unwrap();
        let rec = sidecar(rng, "day", "yard", &r.stem);
        std::fs::write(day.join(format!("{}.jpg", r.stem)), b"x").unwrap();
        std::fs::write(
            day.join(format!("{}.json", r.stem)),
            serde_json::to_vec(&rec).unwrap(),
        )
        .unwrap();
        let mut text = std::fs::read_to_string(day.join(INDEX_FILE)).unwrap_or_default();
        text.push_str(&index_line(&rec));
        text.push_str("\n{ damaged too\n");
        std::fs::write(day.join(INDEX_FILE), text).unwrap();
        rels.push(rel.clone());
        // A review line another process appended.
        let mut q = std::fs::read_to_string(dir.join(REVIEW_QUEUE_FILE)).unwrap();
        q.push_str(&review_line(&rel, "day", "elsewhere", &[Bucket::Empty]));
        q.push('\n');
        std::fs::write(dir.join(REVIEW_QUEUE_FILE), q).unwrap();
    }

    /// Edits in place: no folder time moves, only a walk of everything sees them.
    fn in_place_edits(dir: &Path, rng: &mut Rng, rels: &[String]) {
        let live = existing(dir, rels);
        for _ in 0..4 {
            let rel = rng.pick(&live);
            let frame = Frame::resolve(dir, &rel).unwrap();
            std::fs::write(
                &frame.labels,
                serde_json::to_vec(&a_label_file(rng)).unwrap(),
            )
            .unwrap();
            let rec = sidecar(rng, &frame.rel.scene, &frame.rel.camera, &frame.rel.stem);
            std::fs::write(&frame.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
        }
    }

    /// Fewer review lines: the rows that lost theirs go back to their index line.
    fn shrink_queue(dir: &Path) {
        let path = dir.join(REVIEW_QUEUE_FILE);
        let text = std::fs::read_to_string(&path).unwrap();
        let kept: String = text.lines().step_by(2).map(|l| format!("{l}\n")).collect();
        std::fs::write(&path, kept).unwrap();
    }

    fn all_any() -> Filters {
        Filters {
            source: QueueSource::All,
            status: StatusFilter::Any,
            wanted: Some(wanted_a()),
            ..Filters::default()
        }
    }

    /// Reviewed frames of camera `gate` that test the spot table's rules: a car parked on two
    /// days (12 frames), four more at a box whose IoU to it is 0.6 at whole pixels and just under
    /// at the drawn ones (25.4 px off), two reopened ones (a pending box beside the car: no
    /// export's frame) and one with a training label off the class list (`motorbike`, an alias of
    /// `motorcycle`: left out whole). Returns the reopened and the aliased frames.
    fn spot_cases(dir: &Path, rels: &mut Vec<String>) -> Vec<String> {
        let none = |_: &mut Record| {};
        let reviewed = |boxes: Vec<LabelBox>| LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes,
            ..LabelFile::default()
        };
        let car = |x: f32| {
            cue_box(
                "car",
                [x, 200.0, x + 100.0, 300.0],
                Source::Human,
                BoxState::Accepted,
            )
        };
        let mut put = |i: u32, boxes: Vec<LabelBox>| {
            let date = if i.is_multiple_of(2) {
                "2026-10-20"
            } else {
                "2026-10-21"
            };
            let rel = format!("day/gate/{date}/20261020T{:06}000Z_gate{i}.jpg", 100 + i);
            let time = format!("{date}T{:02}:00:00Z", i % 24);
            let rel = put_cue(dir, &rel, &time, &none, Some(&reviewed(boxes)));
            rels.push(rel.clone());
            rel
        };
        for i in 0..12 {
            put(i, vec![car(300.0)]);
        }
        for i in 12..16 {
            put(i, vec![car(325.4)]);
        }
        let mut odd = Vec::new();
        for i in 16..18 {
            let pending = cue_box(
                "person",
                [10.0, 10.0, 40.0, 90.0],
                Source::Model,
                BoxState::Pending,
            );
            odd.push(put(i, vec![car(300.0), pending]));
        }
        let bike = cue_box(
            "motorbike",
            [50.0, 50.0, 90.0, 90.0],
            Source::Human,
            BoxState::Accepted,
        );
        odd.push(put(18, vec![car(300.0), bike]));
        odd
    }

    /// The spot table of the index's rows is the walk's, observation for observation, and holds
    /// the listed frames an export holds, at their boxes to within a pixel's rounding: every
    /// camera.
    /// `left_out`: frames that must give none (none after the edits).
    fn spots_agree(
        dir: &Path,
        wanted: &(Vec<String>, Vec<String>),
        left_out: &[String],
        round: &str,
    ) {
        let w = Wanted {
            classes: &wanted.0,
            hidden: &wanted.1,
        };
        from_index(dir, &all_any(), None);
        let (stamp, rows) = super::super::reviewed_obs(dir, Some(wanted)).unwrap();
        assert_eq!(
            super::super::rows_version(dir, Some(wanted)),
            Some(stamp),
            "{round}"
        );
        let walked = queue::reviewed_obs(dir, queue::candidates(dir, QueueSource::All), &w);
        assert_eq!(rows, walked, "{round}");
        let table = statics::Table::build(rows.clone());
        assert_eq!(table, statics::Table::build(walked), "{round}");
        // Before the edits (which may rewrite gate's frames), its spot is there.
        assert!(
            left_out.is_empty() || !table.camera("gate").is_empty(),
            "{round}: {table:?}"
        );
        for f in left_out {
            assert!(!rows.iter().any(|o| o.frame == *f), "{round}: {f}");
        }
        let frames = export::reviewed_frames_filtered(
            dir,
            &wanted.0,
            &export::SplitConfig::default(),
            &export::ClassFilter::default(),
        )
        .frames;
        // The export walks every label file; the queue (so the index) knows the frames a line
        // names: a frame no index or review line names is in neither.
        let listed: BTreeSet<String> = queue::candidates(dir, QueueSource::All)
            .into_iter()
            .map(|c| c.rel)
            .collect();
        let exported: Vec<statics::Obs> = statics::observations(&frames, &w)
            .into_iter()
            .filter(|o| listed.contains(&o.frame))
            .collect();
        let key = |o: &statics::Obs| {
            (
                o.frame.clone(),
                o.label.clone(),
                o.bbox.map(|v| (v * 64.0).round() as i64),
            )
        };
        let mut a: Vec<_> = rows.iter().collect();
        let mut b: Vec<_> = exported.iter().collect();
        a.sort_by_key(|o| key(o));
        b.sort_by_key(|o| key(o));
        let names = |v: &[&statics::Obs]| -> BTreeSet<(String, String)> {
            v.iter()
                .map(|o| (o.frame.clone(), o.label.clone()))
                .collect()
        };
        let (na, nb) = (names(&a), names(&b));
        assert_eq!(
            a.len(),
            b.len(),
            "{round}: rows only {:?}, export only {:?}",
            na.difference(&nb).collect::<Vec<_>>(),
            nb.difference(&na).collect::<Vec<_>>()
        );
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(
                (&x.frame, &x.label, &x.camera, &x.day, &x.scene),
                (&y.frame, &y.label, &y.camera, &y.day, &y.scene),
                "{round}"
            );
            for (p, q) in x.bbox.iter().zip(&y.bbox) {
                assert!((p - q).abs() <= 0.5 / 480.0 + 1e-6, "{round}: {x:?} {y:?}");
            }
        }
    }

    /// The test that matters: see the module doc.
    #[test]
    fn equivalence() {
        for seed in [1_u64, 2, 3] {
            let dir = Dir::new();
            set_clock_ahead(&dir, Duration::from_secs(3600));
            let foreign = seed == 3;
            let mut rels = generate(&dir, seed, 120, foreign);
            let (on_drive, on_lane) = precision_frames(&dir, seed, &mut rels);
            let chain = event_frames(&dir, seed, &mut rels);
            let cues = need_frames(&dir, &mut rels);
            let held = heldout_frames(&dir, &mut rels);
            let steer = Arc::new(steer_of(&dir));
            let mut rng = Rng::new(seed ^ 0xabc);
            let (a, b) = (wanted_a(), wanted_b());
            covers_every_case(&dir, &chain);
            covers_need(&dir, &steer, &cues);
            covers_heldout(&dir, &steer, &held);
            let left_out = spot_cases(&dir, &mut rels);
            same_answers(&dir, &a, &steer, &rels, &format!("seed {seed}, built"));
            // Another list of held-out days (the listed day trains now): the index's per-shard
            // parts follow, so it answers as the walk does again.
            let unlisted = Arc::new(Steer {
                heldout_listed: Some(Arc::default()),
                ..(*steer).clone()
            });
            for f in [recommended_all(), recommended_default()] {
                same_order(
                    &dir,
                    &steered(f, &unlisted),
                    &format!("seed {seed}, built, unlisted"),
                );
            }
            // The index's reviewed rows give the parked spots the label files do.
            spots_agree(&dir, &a, &left_out, &format!("seed {seed}, built"));
            let (_, obs) = super::super::reviewed_obs(&dir, Some(&a)).unwrap();
            assert_eq!(
                statics::Table::build(obs).camera("lot"),
                steer.spots.camera("lot")
            );
            assert!(super::super::reviewed_obs(&dir, Some(&wanted_b())).is_none());
            same_order(&dir, &all_any(), &format!("seed {seed}, built"));
            same_order(
                &dir,
                &recommended_all(),
                &format!("seed {seed}, built, recommended"),
            );
            same_order(
                &dir,
                &recommended_default(),
                &format!("seed {seed}, built, default"),
            );
            same_order(
                &dir,
                &steered(recommended_default(), &steer),
                &format!("seed {seed}, built, default, steered"),
            );
            same_order(
                &dir,
                &steered(recommended_all(), &steer),
                &format!("seed {seed}, built, recommended, steered"),
            );
            let refine_all = Filters {
                auto: Some(AutoFilter::Refine),
                ..all_any()
            };
            same_order(&dir, &refine_all, &format!("seed {seed}, built, refine"));
            same_order(
                &dir,
                &balance_all(),
                &format!("seed {seed}, built, balance"),
            );
            let scores: std::collections::BTreeSet<u32> = queue::build(&dir, &balance_all())
                .items
                .iter()
                .filter_map(|i| i.uncertainty.balance.as_ref().map(|b| b.score))
                .collect();
            assert!(
                scores.len() > 2,
                "seed {seed}: a trivial balance order {scores:?}"
            );
            // The camera's rejected dog proposals moved its likely dog below the same on a camera
            // with no history: the kept share is in the order, not a no-op.
            let by_class = Filters {
                balance: queue::Balance::parse("class").unwrap(),
                ..all_any()
            };
            let built = queue::build(&dir, &by_class);
            let place = |rel: &str| built.items.iter().position(|i| i.frame == rel).unwrap();
            let need = |rel: &str| built.items[place(rel)].uncertainty.balance.clone().unwrap();
            let (drive, lane) = (need(&on_drive), need(&on_lane));
            assert_eq!(drive.class.as_deref(), Some("dog"), "seed {seed}");
            assert_eq!(drive.class_kept, Some(0), "seed {seed}");
            assert!(drive.class_proposed >= Some(24), "seed {seed}: {drive:?}");
            assert_eq!(lane.class_proposed, None, "seed {seed}");
            assert!(drive.score < lane.score, "seed {seed}: {drive:?} {lane:?}");
            assert!(place(&on_lane) < place(&on_drive), "seed {seed}");
            same_order(&dir, &by_class, &format!("seed {seed}, built, by class"));
            assert!(index_of(&dir).is_some());

            real_writes(&dir, &mut rng, &mut rels, &a);
            same_answers(
                &dir,
                &a,
                &steer,
                &rels,
                &format!("seed {seed}, real writes"),
            );
            spots_agree(&dir, &a, &[], &format!("seed {seed}, real writes"));
            same_order(
                &dir,
                &balance_all(),
                &format!("seed {seed}, real writes, balance"),
            );
            same_order(
                &dir,
                &refine_all,
                &format!("seed {seed}, real writes, refine"),
            );
            same_order(
                &dir,
                &recommended_all(),
                &format!("seed {seed}, real writes, recommended"),
            );
            same_order(
                &dir,
                &recommended_default(),
                &format!("seed {seed}, real writes, default"),
            );
            same_order(
                &dir,
                &steered(recommended_default(), &steer),
                &format!("seed {seed}, real writes, default, steered"),
            );

            // Another class list: another index, built anew.
            let before = index_of(&dir).unwrap();
            same_answers(
                &dir,
                &b,
                &steer,
                &rels,
                &format!("seed {seed}, class change"),
            );
            assert!(!Arc::ptr_eq(&before, &index_of(&dir).unwrap()));
            assert!(before.cancelled());
            // Back: built anew before the edits below, so that only a scan can see them.
            from_index(&dir, &all_any(), None);

            direct_edits(&dir, &mut rng, &mut rels);
            index_of(&dir).unwrap().pass(Pass::Scan, &|| {});
            same_answers(&dir, &a, &steer, &rels, &format!("seed {seed}, scan"));
            spots_agree(&dir, &a, &[], &format!("seed {seed}, scan"));

            shrink_queue(&dir);
            index_of(&dir).unwrap().pass(Pass::Scan, &|| {});
            same_answers(
                &dir,
                &a,
                &steer,
                &rels,
                &format!("seed {seed}, queue shrunk"),
            );

            in_place_edits(&dir, &mut rng, &rels);
            index_of(&dir).unwrap().pass(Pass::Full, &|| {});
            same_answers(&dir, &a, &steer, &rels, &format!("seed {seed}, full pass"));
            spots_agree(&dir, &a, &[], &format!("seed {seed}, full pass"));
            same_order(&dir, &all_any(), &format!("seed {seed}, full pass"));
            same_order(
                &dir,
                &recommended_all(),
                &format!("seed {seed}, full pass, recommended"),
            );
            same_order(
                &dir,
                &recommended_default(),
                &format!("seed {seed}, full pass, default"),
            );
            same_order(
                &dir,
                &steered(recommended_all(), &steer),
                &format!("seed {seed}, full pass, recommended, steered"),
            );
        }
    }

    /// The candidates of `dir` by day folder of their path.
    fn by_day(dir: &Path) -> BTreeMap<String, usize> {
        let mut days = BTreeMap::new();
        for c in queue::candidates(dir, QueueSource::All) {
            *days.entry(queue::day_of(&c.rel).to_string()).or_default() += 1;
        }
        days
    }

    fn walk(dir: &Path, f: &Filters, after: Option<&str>) -> serde_json::Value {
        json(&Answer::walk(dir, f, after, None))
    }

    /// Make `day` look changed to a scan, also where folder times are coarse: its index file
    /// grows by a blank line, which no reader counts.
    fn change_day(day: &Path) {
        let path = day.join(INDEX_FILE);
        let mut text = std::fs::read_to_string(&path).unwrap_or_default();
        text.push('\n');
        std::fs::write(&path, text).unwrap();
    }

    /// A frame whose files all read, in `dir`.
    fn readable(dir: &Path, rels: &[String]) -> Frame {
        rels.iter()
            .filter_map(|r| Frame::resolve(dir, r))
            .find(|f| f.record().is_ok() && f.labels().is_ok())
            .unwrap()
    }

    #[test]
    fn a_write_during_a_walk_survives_its_swap() {
        for kind in [Pass::Scan, Pass::Full] {
            let dir = Dir::new();
            set_clock_ahead(&dir, Duration::from_secs(3600));
            let rels = generate(&dir, 7, 40, false);
            let f = all_any();
            from_index(&dir, &f, None);
            let frame = readable(&dir, &rels);
            // The scan walks the frame's day: its folder changed.
            change_day(frame.jpg.parent().unwrap());
            let index = index_of(&dir).unwrap();
            let marked = LabelFile {
                status: Status::Skipped,
                disagreement: Some("written during the walk".into()),
                boxes: vec![LabelBox {
                    label: "truck".into(),
                    ..super::super::super::tests_support::auto_box("truck")
                }],
                ..LabelFile::default()
            };
            let ran = std::sync::atomic::AtomicBool::new(false);
            // Between the walk, which read the old file, and its swap: write, then ask.
            index.pass(kind, &|| {
                super::super::super::write(&frame.labels, &marked).unwrap();
                assert_eq!(
                    json(&from_index(&dir, &f, None)),
                    walk(&dir, &f, None),
                    "{kind:?}"
                );
                ran.store(true, Ordering::Release);
            });
            assert!(ran.load(Ordering::Acquire));
            assert_eq!(
                json(&from_index(&dir, &f, None)),
                walk(&dir, &f, None),
                "{kind:?}, after"
            );
            let truck = Filters {
                label: ["truck".to_string()].into(),
                ..f.clone()
            };
            assert_eq!(
                json(&from_index(&dir, &truck, None)),
                walk(&dir, &truck, None)
            );
        }
    }

    #[test]
    fn a_scan_walks_only_what_changed() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 11, 60, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let index = index_of(&dir).unwrap();
        let walked = frames_walked(&dir);
        index.pass(Pass::Scan, &|| {});
        assert_eq!(frames_walked(&dir), walked, "nothing changed");
        // A new frame in one day folder, and its index line.
        let frame = readable(&dir, &rels);
        let day = frame.jpg.parent().unwrap().to_path_buf();
        let stem = "20261021T777777000Z_new";
        let mut rec = empty_record();
        rec.id = stem.into();
        rec.scene = frame.rel.scene.clone();
        rec.camera = frame.rel.camera.clone();
        rec.timestamp = "2026-10-21T00:00:09Z".into();
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&rec).unwrap(),
        )
        .unwrap();
        let mut text = std::fs::read_to_string(day.join(INDEX_FILE)).unwrap_or_default();
        text.push_str(&index_line(&rec));
        text.push('\n');
        std::fs::write(day.join(INDEX_FILE), text).unwrap();
        let key = format!(
            "{}/{}/{}",
            frame.rel.scene, frame.rel.camera, frame.rel.date
        );
        let walked = frames_walked(&dir);
        index.pass(Pass::Scan, &|| {});
        assert_eq!(
            frames_walked(&dir) - walked,
            by_day(&dir)[&key] as u64,
            "only {key}"
        );
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        // A full pass walks everything.
        let walked = frames_walked(&dir);
        index.pass(Pass::Full, &|| {});
        let all = queue::candidates(&dir, QueueSource::All).len() as u64;
        assert_eq!(frames_walked(&dir) - walked, all);
    }

    #[test]
    fn a_foreign_index_line_makes_every_scan_a_full_pass() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 5, 40, true);
        let f = all_any();
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        let index = index_of(&dir).unwrap();
        assert!(index.state.read_recover().foreign);
        // One day changes, but a line of another day may name a frame of it: all is walked. The
        // day changed holds no foreign line itself, so only the index's own mark can say so.
        let own_lines_only = |day: &Path| {
            let names: Vec<String> = day
                .iter()
                .rev()
                .skip(1)
                .take(2)
                .map(|c| c.to_string_lossy().into_owned())
                .collect();
            layout::read_index(&day.join(INDEX_FILE))
                .iter()
                .all(|l| names == [l.camera.clone(), l.scene.clone()])
        };
        let frame = rels
            .iter()
            .filter_map(|r| Frame::resolve(&dir, r))
            .find(|f| {
                f.record().is_ok() && f.labels().is_ok() && own_lines_only(f.jpg.parent().unwrap())
            })
            .expect("a day with no foreign line");
        change_day(frame.jpg.parent().unwrap());
        let walked = frames_walked(&dir);
        index.pass(Pass::Scan, &|| {});
        let all = queue::candidates(&dir, QueueSource::All).len() as u64;
        assert_eq!(frames_walked(&dir) - walked, all);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    fn of_queue() -> Filters {
        Filters {
            source: QueueSource::Queue,
            ..all_any()
        }
    }

    /// The index's answers over every frame and over the queue, which must be the walk's, and what
    /// each counts as unreadable.
    fn both_ways(dir: &Path) -> (Vec<serde_json::Value>, [u64; 2]) {
        let answers: Vec<serde_json::Value> = [all_any(), of_queue()]
            .iter()
            .map(|f| {
                let got = json(&from_index(dir, f, None));
                assert_eq!(got, walk(dir, f, None), "{f:?}");
                got
            })
            .collect();
        let unreadable = [0, 1].map(|i| answers[i]["unreadable"].as_u64().unwrap());
        (answers, unreadable)
    }

    /// Whether `path` now cannot be read (as root it still can, and there is nothing to test).
    #[cfg(unix)]
    fn locked(path: &Path, yes: bool) -> bool {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = if yes { 0o000 } else { 0o644 };
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
        std::fs::read(path).is_err()
    }

    /// N87: a day index and a review queue that cannot be read are counted as the walk counts them,
    /// and read again at the next scan once they can be, though neither their length nor their time
    /// moved.
    #[cfg(unix)]
    #[test]
    fn a_file_that_could_not_be_read_is_tried_again_at_the_next_scan() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 31, 60, false);
        let day = readable(&dir, &rels).jpg.parent().unwrap().to_path_buf();
        let files = [day.join(INDEX_FILE), dir.join(REVIEW_QUEUE_FILE)];
        let grow = |file: &Path| {
            let mut text = std::fs::read_to_string(file).unwrap();
            text.push('\n');
            std::fs::write(file, text).unwrap();
        };
        files.iter().for_each(|f| grow(f));
        let (whole, [all, queue]) = both_ways(&dir);
        let index = index_of(&dir).unwrap();
        // What the queue alone lists is unread as one file, its damaged lines among it.
        let unread = |file: &Path| {
            let got = both_ways(&dir).1;
            if file == files[0] {
                assert_eq!(got, [all + 1, queue], "{}", file.display());
            } else {
                assert_eq!(got[1], 1, "{}", file.display());
            }
        };
        for file in &files {
            // Changed, so the scan looks at it, and unreadable when it does.
            grow(file);
            if !locked(file, true) {
                return;
            }
            index.pass(Pass::Scan, &|| {});
            unread(file);
            // Still so at the next scan; then it reads again.
            index.pass(Pass::Scan, &|| {});
            unread(file);
            locked(file, false);
            index.pass(Pass::Scan, &|| {});
            assert_eq!(both_ways(&dir).0, whole, "{}", file.display());
        }
        // The queue goes unread while only a day changed: that day's rows were made without it.
        change_day(&day);
        locked(&files[1], true);
        index.pass(Pass::Scan, &|| {});
        index.pass(Pass::Scan, &|| {});
        unread(&files[1]);
        locked(&files[1], false);
        index.pass(Pass::Scan, &|| {});
        assert_eq!(both_ways(&dir).0, whole);
    }

    /// A file that stays unreadable is not walked again at every scan: with a line of another day in the
    /// index that would be everything, each minute. It is walked once more when it reads again.
    #[cfg(unix)]
    #[test]
    fn a_file_that_stays_unreadable_is_walked_once() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 5, 40, true);
        let f = all_any();
        let _ = json(&from_index(&dir, &f, None));
        let index = index_of(&dir).unwrap();
        assert!(index.state.read_recover().foreign);
        // A day whose own lines are not foreign, so the mark stays while it is unread.
        let own_lines_only = |day: &Path| {
            let lines = layout::read_index(&day.join(INDEX_FILE));
            let camera = day.parent().unwrap();
            let own = |scene: &str, name: &str| camera.ends_with(Path::new(scene).join(name));
            !lines.is_empty() && lines.iter().all(|l| own(&l.scene, &l.camera))
        };
        let day = rels
            .iter()
            .filter_map(|r| Some(Frame::resolve(&dir, r)?.jpg.parent()?.to_path_buf()))
            .find(|day| own_lines_only(day))
            .expect("a day with no foreign line");
        let files = [day.join(INDEX_FILE), dir.join(REVIEW_QUEUE_FILE)];
        let scan = || {
            let before = frames_walked(&dir);
            index.pass(Pass::Scan, &|| {});
            frames_walked(&dir) - before
        };
        for file in &files {
            let name = file.display();
            let mut text = std::fs::read_to_string(file).unwrap();
            text.push('\n');
            std::fs::write(file, text).unwrap();
            if !locked(file, true) {
                return;
            }
            // Seen at the first scan; the queue's frames then leave their days, walked at the second.
            scan();
            scan();
            assert!(index.state.read_recover().foreign);
            let walks: Vec<u64> = (0..4).map(|_| scan()).collect();
            assert_eq!(walks, [0; 4], "{name}");
            assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
            locked(file, false);
            scan();
            scan();
            assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
            assert_eq!(scan(), 0, "{name}");
        }
        // Something that opens and does not read is still unreadable.
        std::fs::remove_file(&files[0]).unwrap();
        std::fs::create_dir(&files[0]).unwrap();
        scan();
        scan();
        assert_eq!([scan(), scan()], [0, 0]);
    }

    /// N87, N91: the days of a camera folder that could not be listed are missing from the index as
    /// from the walk, both count the folder, and the next scan finds the days again.
    #[test]
    fn a_folder_that_could_not_be_listed_counts_as_the_walk_counts_it() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 37, 60, false);
        let frame = readable(&dir, &rels);
        // As the walk names it (`Frame` resolves links on the way).
        let camera = dir.join(&frame.rel.scene).join(&frame.rel.camera);
        // Unlistable from the first build on.
        let broken = layout::break_off(&camera, 0);
        let (_, [cut, _]) = both_ways(&dir);
        let index = index_of(&dir).unwrap();
        drop(broken);
        index.pass(Pass::Scan, &|| {});
        let (whole, _) = both_ways(&dir);
        assert!(whole[0]["total"].as_u64() > Some(0));
        // Then in a scan and in a full pass.
        for pass in [Pass::Scan, Pass::Full] {
            let broken = layout::break_off(&camera, 0);
            index.pass(pass, &|| {});
            let (answers, [n, _]) = both_ways(&dir);
            assert_eq!(n, cut, "{pass:?}");
            assert_ne!(answers[0], whole[0], "{pass:?}");
            drop(broken);
            index.pass(Pass::Scan, &|| {});
            assert_eq!(both_ways(&dir).0, whole, "{pass:?}");
        }
    }

    #[test]
    fn a_query_during_the_build_answers_from_the_rows_so_far_and_moves_on() {
        let dir = Dir::new();
        // Under `WALK_SERIAL_UNDER` frames: one thread walks, a day at a time, newest first (the
        // anchor frames `generate` adds count too: with 24 + 8 the walk went parallel and the
        // held build's count raced).
        generate(&dir, 13, 16, false);
        let days = by_day(&dir);
        let date = |k: &str| k.rsplit('/').next().unwrap().to_string();
        let (first, n) = days
            .iter()
            .max_by_key(|(k, _)| (date(k), (*k).clone()))
            .map(|(k, n)| (k.clone(), *n))
            .unwrap();
        let total: usize = days.values().sum();
        assert!(
            total < crate::parallel::WALK_SERIAL_UNDER,
            "{total} frames: the walk must be on one thread for this test"
        );
        let f = all_any();
        let hold = hold_after(&dir, n as u64);
        let started = Instant::now();
        let _ = super::super::answer(&dir, &f, None, None).unwrap();
        assert!(hold.reached(), "the build stops after the first day");
        let a = super::super::answer(&dir, &f, None, None).unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "a held build does not hold queries"
        );
        assert_eq!(
            a.indexing,
            Some(Indexing {
                done: n as u64,
                total: total as u64
            })
        );
        let v = json(&a);
        assert_eq!(
            v["indexing"],
            serde_json::json!({"done": n, "total": total})
        );
        // Only that day's frames, and Next goes round them.
        let item = a.item.clone().expect("the first day has a frame to show");
        assert!(item.frame.starts_with(&first), "{} of {first}", item.frame);
        let mut after = item.frame.clone();
        for _ in 0..a.total + 1 {
            let next = super::super::answer(&dir, &f, Some(&after), None).unwrap();
            let shown = next.item.expect("Next always shows a frame");
            assert!(shown.frame.starts_with(&first));
            after = shown.frame;
        }
        // A frame the rows do not have yet: the first again.
        let elsewhere =
            super::super::answer(&dir, &f, Some("ir/gate/2026-10-20/x.jpg"), None).unwrap();
        assert_eq!(elsewhere.position, Some(1));
        drop(hold);
        let done = from_index(&dir, &f, None);
        assert_eq!(json(&done), walk(&dir, &f, None));
        assert!(json(&done).get("indexing").is_none());
    }

    #[test]
    fn with_nothing_walked_yet_an_answer_says_how_much_is_to_come() {
        let dir = Dir::new();
        generate(&dir, 17, 20, false);
        let total = queue::candidates(&dir, QueueSource::All).len() as u64;
        let f = all_any();
        let hold = hold(&dir);
        // The first answer, which may come before the thread read a line, knows the total.
        let first = super::super::answer(&dir, &f, None, None).unwrap();
        assert_eq!(first.indexing, Some(Indexing { done: 0, total }));
        assert!(hold.reached());
        let a = super::super::answer(&dir, &f, None, None).unwrap();
        assert_eq!(a.indexing, Some(Indexing { done: 0, total }));
        assert!(a.item.is_none() && a.total == 0);
        hold.release();
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    #[test]
    fn an_idle_index_goes_with_its_thread() {
        let dir = Dir::new();
        generate(&dir, 19, 10, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let first = index_of(&dir).unwrap();
        // Idle by the flag, not by a short `idle` time: the idle clock starts at the query, before
        // the build it waits for, so on a loaded machine a build (or the next answer) could outlast
        // any short time and the index went before the test looked at it.
        make_idle(&first);
        let until = Instant::now() + Duration::from_secs(30);
        while index_of(&dir).is_some() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(index_of(&dir).is_none(), "dropped when idle");
        assert!(first.cancelled());
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        assert!(!Arc::ptr_eq(&first, &index_of(&dir).unwrap()), "a new one");
    }

    #[test]
    fn over_the_ceiling_the_folder_walks_until_another_folder_is_chosen() {
        let (dir, other) = (Dir::new(), Dir::new());
        generate(&dir, 23, 20, false);
        generate(&other, 29, 10, false);
        force_together(&[&dir, &other]);
        set_timing(&dir, |t| t.ceiling = 1);
        let f = all_any();
        assert!(super::super::answer(&dir, &f, None, None).is_none(), "walk");
        assert!(index_of(&dir).is_none());
        let walked = frames_walked(&dir);
        assert!(super::super::answer(&dir, &f, None, None).is_none());
        assert_eq!(frames_walked(&dir), walked, "not tried again");
        // Another folder, then this one again: it is tried again.
        assert!(super::super::answer(&other, &f, None, None).is_some());
        set_timing(&dir, |t| t.ceiling = INDEX_CEILING);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        assert!(index_of(&other).is_none(), "one folder at a time");
    }

    const INDEX_CEILING: usize = super::super::INDEX_CEILING_BYTES;

    /// The day folders of `dir`'s frames that are there (a line may name one that is not).
    fn day_dirs(dir: &Path) -> Vec<PathBuf> {
        by_day(dir)
            .keys()
            .map(|key| dir.join(key))
            .filter(|d| d.is_dir())
            .collect()
    }

    #[test]
    fn a_walk_stops_where_it_passes_the_ceiling() {
        for kind in [Pass::Scan, Pass::Full] {
            let dir = Dir::new();
            // So that the scan's stats see every change, whatever the folder times.
            set_clock_ahead(&dir, Duration::from_secs(3600));
            generate(&dir, 47, 200, false);
            let f = all_any();
            assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
            let index = index_of(&dir).unwrap();
            let days = day_dirs(&dir);
            assert!(days.len() >= 20, "{} day folders", days.len());
            if kind == Pass::Scan {
                // Every day changed: the scan walks them all.
                days.iter().for_each(|d| change_day(d));
            }
            // A third of the rows' worth on top of the names: the walk passes it a third of the
            // way in, with at most WALK_THREADS_MAX shards in progress then.
            let rows = index.state.read_recover().bytes();
            let names = index.names.read_recover().bytes();
            set_ceiling_now(&dir, names + rows / 3);
            let all = queue::candidates(&dir, QueueSource::All).len() as u64;
            let walked = frames_walked(&dir);
            index.pass(kind, &|| panic!("{kind:?}: no swap once over the ceiling"));
            let read = frames_walked(&dir) - walked;
            assert!(
                read < all * 3 / 4,
                "{kind:?}: {read} of {all} frames read before the walk stopped"
            );
            assert!(index.cancelled() && index_of(&dir).is_none(), "{kind:?}");
            let hub = HUB.lock_recover();
            let refused = hub.refused.iter().find(|r| r.dir == *dir).unwrap();
            assert!(refused.until.is_none(), "{kind:?}: refused for good");
        }
    }

    #[test]
    fn a_walk_of_everything_drops_an_index_of_mostly_unused_names() {
        let dir = Dir::new();
        let rels = generate(&dir, 53, 40, false);
        set_timing(&dir, |t| t.compact = 1);
        let f = all_any();
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        let first = index_of(&dir).unwrap();
        // Nothing relabelled: every name a row uses, the index stays.
        first.pass(Pass::Full, &|| {});
        assert!(
            Arc::ptr_eq(&first, &index_of(&dir).unwrap()),
            "no unused names, no rebuild"
        );
        // A frame relabelled twice: the class set of the first label is no row's any more.
        let frame = readable(&dir, &rels);
        for label in ["zebra", "giraffe"] {
            let file = LabelFile {
                status: Status::Skipped,
                boxes: vec![LabelBox {
                    label: label.into(),
                    ..super::super::super::tests_support::auto_box(label)
                }],
                ..LabelFile::default()
            };
            super::super::super::write(&frame.labels, &file).unwrap();
            assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        }
        let unused = {
            let state = first.state.read_recover();
            let rows = state.shards.values().flat_map(|s| &s.rows);
            first.names.read_recover().unused_bytes(rows)
        };
        assert!(unused > 0, "the zebra's names are left behind");
        first.pass(Pass::Full, &|| {});
        assert!(first.cancelled() && index_of(&dir).is_none(), "dropped");
        assert!(
            !HUB.lock_recover().refused.iter().any(|r| r.dir == *dir),
            "not refused: the next query builds a fresh one"
        );
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        let second = index_of(&dir).unwrap();
        assert!(!Arc::ptr_eq(&first, &second), "a new index");
        assert!(super::served(&dir), "answered by it");
        let unused = {
            let state = second.state.read_recover();
            let rows = state.shards.values().flat_map(|s| &s.rows);
            second.names.read_recover().unused_bytes(rows)
        };
        assert_eq!(unused, 0, "a fresh interner");
    }

    #[test]
    fn a_panic_in_the_build_leaves_the_folder_walking() {
        let dir = Dir::new();
        generate(&dir, 31, 20, false);
        panic_at(&dir, 2);
        let f = all_any();
        let started = Instant::now();
        assert!(super::super::answer(&dir, &f, None, None).is_none());
        assert!(started.elapsed() < Duration::from_secs(10), "no hang");
        assert!(index_of(&dir).is_none());
        let walked = frames_walked(&dir);
        assert!(
            super::super::answer(&dir, &f, None, None).is_none(),
            "walks for now"
        );
        assert_eq!(frames_walked(&dir), walked);
        let hub = HUB.lock_recover();
        let refused = hub.refused.iter().find(|r| r.dir == *dir).unwrap();
        assert!(refused.until.is_some(), "for a while, not for good");
    }

    /// While the thread of a build that panicked ends, the index never looks built: a query in between took
    /// its rows so far for the whole folder.
    #[test]
    fn a_build_that_panicked_never_looks_finished() {
        let dir = Dir::new();
        generate(&dir, 31, 20, false);
        // Held at the first frame of a day of two or more, the panic at its second: no day's rows go in
        // between, which takes the lock held below.
        let mut days: Vec<(String, u64)> = by_day(&dir)
            .into_iter()
            .map(|(key, n)| (key, n as u64))
            .collect();
        days.sort_by_key(|(key, _)| {
            let date = key.rsplit('/').next().unwrap().to_string();
            std::cmp::Reverse((date, key.clone()))
        });
        let day = days.iter().position(|(_, n)| *n > 1).unwrap();
        let before: u64 = days[..day].iter().map(|(_, n)| n).sum();
        panic_at(&dir, before + 1);
        let hold = hold_after(&dir, before);
        let first = super::super::answer(&dir, &all_any(), None, None).unwrap();
        assert!(first.indexing.is_some());
        assert!(hold.reached());
        let index = index_of(&dir).unwrap();
        let hub = HUB.lock_recover();
        hold.release();
        let until = Instant::now() + Duration::from_millis(300);
        while Instant::now() < until {
            assert!(
                index.building.load(Ordering::Acquire) || index.cancelled(),
                "neither building nor cancelled: its rows pass for all of them"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(hub);
        assert!(super::super::answer(&dir, &all_any(), None, None).is_none());
    }

    #[test]
    fn a_folder_switch_drops_the_other_index() {
        let (a, b) = (Dir::new(), Dir::new());
        generate(&a, 37, 10, false);
        generate(&b, 41, 10, false);
        force_together(&[&a, &b]);
        let f = all_any();
        assert_eq!(json(&from_index(&a, &f, None)), walk(&a, &f, None));
        let first = index_of(&a).unwrap();
        assert_eq!(json(&from_index(&b, &f, None)), walk(&b, &f, None));
        assert!(first.cancelled() && index_of(&a).is_none());
        assert_eq!(json(&from_index(&a, &f, None)), walk(&a, &f, None));
        assert!(index_of(&b).is_none());
    }

    #[test]
    fn a_folder_that_went_drops_its_index() {
        let dir = Dir::new();
        generate(&dir, 43, 10, false);
        let f = all_any();
        from_index(&dir, &f, None);
        std::fs::remove_dir_all(&*dir).unwrap();
        assert!(super::super::answer(&dir, &f, None, None).is_none());
        assert!(index_of(&dir).is_none());
    }

    #[test]
    fn more_writes_than_the_dirty_set_holds_go_stale_and_are_walked() {
        let dir = Dir::new();
        let rels = generate(&dir, 47, 40, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let frame = readable(&dir, &rels);
        let day = frame.labels.parent().unwrap().to_path_buf();
        let index = index_of(&dir).unwrap();
        // The thread cannot start a pass while this is held. A stale day wakes it, and a pass
        // reads what is pending (the queue file is new, so racy) and takes the stale days: the
        // log below would be what is left, not what the writes made of it.
        let walking = index.walk.lock_recover();
        // As a bulk action would: more label files than the set takes, one of them real.
        for i in 0..DIRTY_MAX + 50 {
            super::super::written(&day.join(format!("20261021T{i:06}999Z_x{LABELS_SUFFIX}")));
        }
        super::super::super::write(
            &frame.labels,
            &LabelFile {
                status: Status::Skipped,
                ..LabelFile::default()
            },
        )
        .unwrap();
        {
            let hub = HUB.lock_recover();
            let c = hub.current.iter().find(|c| c.index.dir == *dir).unwrap();
            assert_eq!(c.log.pending.rels.len(), DIRTY_MAX);
            assert!(c.log.stale.contains(queue::day_of(&format!(
                "{}/{}/{}/x.jpg",
                frame.rel.scene, frame.rel.camera, frame.rel.date
            ))));
        }
        drop(walking);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        let skipped = Filters {
            status: StatusFilter::Is(Status::Skipped),
            ..f.clone()
        };
        assert_eq!(
            json(&from_index(&dir, &skipped, None)),
            walk(&dir, &skipped, None)
        );
    }

    #[test]
    fn a_frame_retention_took_unseen_is_never_shown() {
        let dir = Dir::new();
        generate(&dir, 53, 40, false);
        let f = all_any();
        let first = from_index(&dir, &f, None);
        let shown: Vec<String> = first
            .item
            .iter()
            .map(|i| i.frame.clone())
            .chain(first.upcoming.iter().take(2).cloned())
            .collect();
        for rel in &shown {
            // No label file goes, so no writer tells the index.
            std::fs::remove_file(Frame::resolve(&dir, rel).unwrap().jpg).unwrap();
        }
        let a = from_index(&dir, &f, None);
        let now: Vec<&String> = a.item.iter().map(|i| &i.frame).chain(&a.upcoming).collect();
        assert!(now.iter().all(|r| !shown.contains(r)), "{now:?} {shown:?}");
        // Marked gone, so the counts are the walk's again too.
        assert_eq!(json(&a), walk(&dir, &f, None));
    }

    #[test]
    fn labels_of_other_folders_and_other_files_are_ignored() {
        let dir = Dir::new();
        generate(&dir, 59, 10, false);
        let log = super::super::Log::new(&dir);
        let canon = dir.canonicalize().unwrap();
        let label = |root: &Path| {
            root.join("ir/gate/2026-10-21")
                .join(format!("s{LABELS_SUFFIX}"))
        };
        assert_eq!(
            log.rel_of(&label(&dir)).as_deref(),
            Some("ir/gate/2026-10-21/s.jpg")
        );
        assert_eq!(
            log.rel_of(&label(&canon)).as_deref(),
            Some("ir/gate/2026-10-21/s.jpg")
        );
        assert_eq!(
            log.rel_of(&label(&std::env::temp_dir().join("elsewhere"))),
            None
        );
        assert_eq!(
            log.rel_of(
                &dir.join("ir/gate/2026-10-21/deeper")
                    .join(format!("s{LABELS_SUFFIX}"))
            ),
            None
        );
        assert_eq!(log.rel_of(&dir.join("ir/gate/2026-10-21/s.json")), None);
        assert_eq!(log.rel_of(&dir.join(format!("s{LABELS_SUFFIX}"))), None);
    }

    /// A label write that changes only the suggestions (a check's, then a reviewer's answer) moves
    /// the frame into `auto=refine` and out again, as the walk sees it.
    #[test]
    fn a_write_of_suggestions_alone_moves_a_frame_in_and_out_of_auto_refine() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 89, 20, false);
        let frame = readable(&dir, &rels);
        let car = LabelBox {
            bbox: PLACES[3],
            state: BoxState::Accepted,
            ..super::super::super::tests_support::auto_box("car")
        };
        let plain = LabelFile {
            status: Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes: vec![car],
            ..LabelFile::default()
        };
        super::super::super::write(&frame.labels, &plain).unwrap();
        let mut f = all_any();
        f.auto = Some(AutoFilter::Refine);
        // How many frames the index lists, the walk's answer checked whole.
        let listed = |f: &Filters| {
            let a = from_index(&dir, f, None);
            assert_eq!(json(&a), walk(&dir, f, None), "{f:?}");
            a.total
        };
        let (before, verify_before, add_before) = (
            listed(&f),
            listed(&Filters {
                refine_kind: Some(refine::Kind::Verify),
                ..f.clone()
            }),
            listed(&Filters {
                refine_kind: Some(refine::Kind::Add),
                ..f.clone()
            }),
        );
        let verify = refine::Suggestion {
            kind: refine::Kind::Verify,
            target: Some(PLACES[3]),
            target_label: Some("car".into()),
            bbox: None,
            label: None,
            score: None,
            why: "no fold model found it".into(),
            spot: None,
            answer: None,
            run: "r1".into(),
        };
        let wrote = super::super::super::update(&frame.labels, |old| {
            let mut l = old.unwrap();
            let done = refine::apply(&mut l, vec![verify.clone()], &[refine::Kind::Verify]);
            assert_eq!(done.written, 1);
            Ok(Some(l))
        })
        .unwrap();
        assert!(wrote);
        assert_eq!(listed(&f), before + 1, "a check's suggestions alone");
        let verify_only = Filters {
            refine_kind: Some(refine::Kind::Verify),
            ..f.clone()
        };
        assert_eq!(listed(&verify_only), verify_before + 1);
        let adds = Filters {
            refine_kind: Some(refine::Kind::Add),
            ..f.clone()
        };
        assert_eq!(listed(&adds), add_before);
        super::super::super::update(&frame.labels, |old| {
            let mut l = old.unwrap();
            assert!(refine::accept(&mut l, 0, None));
            Ok(Some(l))
        })
        .unwrap();
        assert_eq!(listed(&f), before, "answered: kept");
        assert_eq!(listed(&verify_only), verify_before);
        assert!(served(&dir));
    }

    /// A drain that re-reads an unchanged review queue moves no shard's version, so the need
    /// cache's parts are served again; a real change moves its shard's only.
    #[test]
    fn an_unchanged_queue_drain_keeps_the_need_cache() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let mut rels = generate(&dir, 5, 60, false);
        need_frames(&dir, &mut rels);
        let steer = Arc::new(steer_of(&dir));
        let f = steered(recommended_all(), &steer);
        let first = json(&from_index(&dir, &f, None));
        let index = index_of(&dir).unwrap();
        let versions = || -> BTreeMap<String, u64> {
            index
                .state
                .read_recover()
                .shards
                .values()
                .map(|s| (s.day.clone(), s.version))
                .collect()
        };
        let before = versions();
        let made = || index.need.made.load(Ordering::Relaxed);
        let hits = || index.need.hits.load(Ordering::Relaxed);
        let (m0, h0) = (made(), hits());
        assert!(m0 > 0);
        // The queue file "gained lines" that change nothing: every part is a hit.
        super::super::queue_written(&dir);
        assert_eq!(json(&from_index(&dir, &f, None)), first);
        assert_eq!(versions(), before, "an unchanged drain moved a version");
        assert_eq!(made(), m0, "a part was made again");
        assert!(hits() > h0);
        // A new review line for a frame that had none moves that frame's shard alone.
        let moved = rels
            .iter()
            .find(|r| {
                let q = std::fs::read_to_string(dir.join(REVIEW_QUEUE_FILE)).unwrap();
                !q.contains(r.as_str())
            })
            .cloned();
        if let Some(rel) = moved {
            layout::append_review(&dir, std::slice::from_ref(&rel)).unwrap();
            super::super::queue_written(&dir);
            from_index(&dir, &f, None);
            let after = versions();
            let changed: Vec<&String> = after
                .iter()
                .filter(|(d, v)| before.get(*d) != Some(*v))
                .map(|(d, _)| d)
                .collect();
            assert_eq!(changed, [&queue::day_of(&rel).to_string()], "{rel}");
        }
        // The cache counts in the index's bytes.
        assert!(index.need.bytes() > 0 && index.bytes() > index.need.bytes());
    }

    #[test]
    fn rows_keep_their_size() {
        use super::super::row::{Cand, Part, Row, Side};
        // A field that grows the row grows a 300,000 frame index by 300 kB a byte: say so here.
        assert_eq!(size_of::<Cand>(), 12);
        assert_eq!(size_of::<Side>(), 36);
        assert_eq!(size_of::<Part>(), 48);
        assert_eq!(size_of::<Row>(), 108);
        // And each need candidate in the shard's arena.
        assert_eq!(size_of::<need::CellBox>(), 12);
    }

    #[test]
    fn big_counts_do_not_saturate() {
        let dir = Dir::new();
        let rel = "ir/gate/2026-10-21/20261021T000001000Z_many.jpg";
        let day = dir.join("ir/gate/2026-10-21");
        std::fs::create_dir_all(&day).unwrap();
        let mut rec = empty_record();
        rec.id = "20261021T000001000Z_many".into();
        rec.scene = "ir".into();
        rec.camera = "gate".into();
        rec.suppressed = (0..300)
            .map(|i| Suppressed {
                label: "person".into(),
                score: 0.4,
                bbox: [i as f32, 0.0, i as f32 + 1.0, 1.0],
                reason: "x".into(),
            })
            .collect();
        std::fs::write(day.join("20261021T000001000Z_many.jpg"), b"x").unwrap();
        std::fs::write(
            day.join("20261021T000001000Z_many.json"),
            serde_json::to_vec(&rec).unwrap(),
        )
        .unwrap();
        let mut b = super::super::super::tests_support::auto_box("person");
        b.auto.triage = Some(Triage::Review);
        let boxes: Vec<LabelBox> = (0..600)
            .map(|i| LabelBox {
                bbox: [i as f32 * 3.0, 0.0, i as f32 * 3.0 + 2.0, 2.0],
                ..b.clone()
            })
            .collect();
        let f = LabelFile {
            boxes,
            ..LabelFile::default()
        };
        let path = day.join(format!("20261021T000001000Z_many{LABELS_SUFFIX}"));
        std::fs::write(&path, serde_json::to_vec(&f).unwrap()).unwrap();
        layout::append_review(&dir, &[rel.to_string()]).unwrap();
        let q = Filters::default();
        let a = from_index(&dir, &q, None);
        assert_eq!(a.item.as_ref().unwrap().uncertainty.auto_review, 600);
        assert_eq!(a.item.as_ref().unwrap().uncertainty.suppressed, 300);
        assert_eq!(json(&a), walk(&dir, &q, None));
        // Reviewed: 600 hard negatives, and as many training boxes.
        let mut f = f;
        f.status = Status::Reviewed;
        for (i, b) in f.boxes.iter_mut().enumerate() {
            b.state = if i % 2 == 0 {
                BoxState::Rejected
            } else {
                BoxState::Accepted
            };
            b.auto.triage = None;
        }
        super::super::super::write(&path, &f).unwrap();
        let any = Filters {
            status: StatusFilter::Any,
            ..q
        };
        let a = from_index(&dir, &any, None);
        assert_eq!(a.counts.rejected_boxes, 300);
        assert_eq!(a.counts.per_class["person"], 300);
        assert_eq!(json(&a), walk(&dir, &any, None));
    }

    /// The design budget: a 300,000 frame folder of the shape a long-running service collects
    /// (10 cameras, a year of days, an index line per frame, a third with a label file, a few
    /// re-label notes) stays under 64 MB.
    #[test]
    fn a_300k_frame_index_fits_its_budget() {
        use super::super::row::{Derive, Encoded, Encoder, Names, Shard};
        let wanted = wanted_a();
        let derive = Derive::new(Some(&wanted));
        let names = RwLock::new(Names::default());
        let encoder = Encoder {
            derive: &derive,
            names: &names,
        };
        let mut rng = Rng::new(300);
        let mut state = super::super::State::default();
        let (cameras, days, per_day) = (10, 365, 300_000 / (10 * 365) + 1);
        let mut frames = 0;
        for camera in 0..cameras {
            for d in 0..days {
                let date = format!("2026-{:02}-{:02}", 1 + d / 28 % 12, 1 + d % 28);
                let key = format!("night/cam{camera}/{date}");
                let mut shard = Shard::new(key);
                for i in 0..per_day {
                    if frames == 300_000 {
                        break;
                    }
                    frames += 1;
                    let stem = format!("20260101T{i:06}123Z_{:08x}", rng.below(1 << 30));
                    let mut rec = empty_record();
                    rec.model = "IPcam-general".into();
                    rec.timestamp = "2026-01-01T00:00:00.123Z".into();
                    rec.predictions = vec![det(&mut rng)];
                    rec.raw = rec.predictions.clone();
                    let label = rng.one_in(3).then(|| a_label_file(&mut rng));
                    let (part, mut note, part_boxes) = derive.part(label.as_ref(), &names);
                    if !rng.one_in(100) {
                        note = None;
                    }
                    let c = queue::Candidate {
                        rel: String::new(),
                        scene: "night".into(),
                        camera: format!("cam{camera}"),
                        buckets: vec![rng.pick(&Bucket::ALL)],
                        queued: rng.one_in(5),
                    };
                    shard.push(
                        &stem,
                        false,
                        c.queued,
                        encoder.cand(&c),
                        Encoded {
                            gone: false,
                            side: Some(encoder.side(&rec)),
                            part,
                            part_boxes,
                            note,
                        },
                    );
                }
                shard.shrink();
                state.shards.insert(shard.day.clone(), shard);
            }
        }
        assert_eq!(frames, 300_000);
        let bytes = state.bytes() + names.read_recover().bytes();
        eprintln!("300k frames: {} bytes, {} a frame", bytes, bytes / 300_000);
        assert!(bytes < 64 * 1024 * 1024, "{bytes} bytes");
    }

    #[test]
    fn writes_during_the_first_build_are_in_the_answer_after_it() {
        let dir = Dir::new();
        let rels = generate(&dir, 61, 24, false);
        let days = by_day(&dir);
        let date = |k: &str| k.rsplit('/').next().unwrap().to_string();
        let (first, n) = days
            .iter()
            .max_by_key(|(k, _)| (date(k), (*k).clone()))
            .map(|(k, n)| (k.clone(), *n))
            .unwrap();
        let f = all_any();
        let hold = hold_after(&dir, n as u64);
        let _ = super::super::answer(&dir, &f, None, None).unwrap();
        assert!(hold.reached());
        // One frame of the day already in, one of a day still to come.
        let frames: Vec<Frame> = existing(&dir, &rels)
            .iter()
            .filter_map(|r| Frame::resolve(&dir, r))
            .filter(|fr| fr.labels().is_ok() && fr.record().is_ok())
            .collect();
        let inside = frames
            .iter()
            .find(|fr| fr.jpg.to_string_lossy().contains(&first));
        let outside = frames
            .iter()
            .find(|fr| !fr.jpg.to_string_lossy().contains(&first));
        for frame in inside.into_iter().chain(outside) {
            super::super::super::write(
                &frame.labels,
                &LabelFile {
                    status: Status::Skipped,
                    disagreement: Some("during the build".into()),
                    ..LabelFile::default()
                },
            )
            .unwrap();
        }
        let during = super::super::answer(&dir, &f, None, None).unwrap();
        assert!(during.indexing.is_some());
        hold.release();
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    #[test]
    fn stale_days_show_as_indexing_until_walked() {
        let dir = Dir::new();
        // Nothing racy: only the stale day is walked.
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 67, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let frame = readable(&dir, &rels);
        let day = frame.jpg.parent().unwrap().to_path_buf();
        let hold = hold(&dir);
        super::super::day_written(&day);
        assert!(hold.reached(), "the thread walks a stale day at once");
        let a = super::super::answer(&dir, &f, None, None).unwrap();
        let rows = queue::candidates(&dir, QueueSource::All).len() as u64;
        let i = a.indexing.unwrap();
        assert_eq!(i.total, rows);
        assert_eq!(
            i.done,
            rows - by_day(&dir)[&format!(
                "{}/{}/{}",
                frame.rel.scene, frame.rel.camera, frame.rel.date
            )] as u64
        );
        drop(hold);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    #[test]
    fn a_rewritten_index_file_is_walked_again() {
        let dir = Dir::new();
        let rels = generate(&dir, 71, 30, false);
        let f = all_any();
        let a = from_index(&dir, &f, None);
        // A frame not shown goes, and retention rewrites its day's index without it.
        let shown: Vec<&String> = a.item.iter().map(|i| &i.frame).chain(&a.upcoming).collect();
        let frame = rels
            .iter()
            .filter(|r| !shown.contains(r))
            .filter_map(|r| Frame::resolve(&dir, r))
            .find(|fr| fr.record().is_ok() && fr.labels().is_ok_and(|l| l.is_none()))
            .unwrap();
        std::fs::remove_file(&frame.jpg).unwrap();
        layout::rewrite_index(frame.jpg.parent().unwrap()).unwrap();
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    #[test]
    fn the_thread_finds_what_changed_on_its_own() {
        let dir = Dir::new();
        fast_timing(&dir);
        let rels = generate(&dir, 73, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        // Another process saves a label file: a rename, so its folder's time moves.
        let frame = readable(&dir, &rels);
        let tmp = frame.labels.with_extension("tmp");
        let skipped = LabelFile {
            status: Status::Skipped,
            ..LabelFile::default()
        };
        std::fs::write(&tmp, serde_json::to_vec(&skipped).unwrap()).unwrap();
        std::fs::rename(&tmp, &frame.labels).unwrap();
        let until = Instant::now() + Duration::from_secs(10);
        let want = walk(&dir, &f, None);
        while json(&from_index(&dir, &f, None)) != want && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(json(&from_index(&dir, &f, None)), want);
    }

    /// `indexing` means frames to come: never `done == total`. That showed as "Indexing 20000 of
    /// 20000" for one poll at the end of a build, and while stale days hold no row.
    #[test]
    fn indexing_never_says_all_of_them_are_done() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 79, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let index = index_of(&dir).unwrap();
        let rows = index.state.read_recover().rows();
        // The thread cannot start a pass while this is held: the states below stay put.
        let walking = index.walk.lock_recover();
        // The end of a build: every day in, only the last swap left.
        index.building.store(true, Ordering::Release);
        index.done.store(rows, Ordering::Release);
        index.total.store(rows, Ordering::Release);
        assert_eq!(index.indexing(), None);
        index.done.store(rows - 1, Ordering::Release);
        assert_eq!(
            index.indexing(),
            Some(Indexing {
                done: rows - 1,
                total: rows
            })
        );
        index.building.store(false, Ordering::Release);
        // A stale day with no row: a label file of a frame no line names.
        let stale = |day: &str| {
            let mut hub = HUB.lock_recover();
            let c = hub.of(&index).unwrap();
            c.log.stale.clear();
            c.log.stale.insert(day.to_string());
        };
        stale("ir/nowhere/2026-10-21");
        assert_eq!(index.indexing(), None);
        // A stale day with rows: those are behind.
        let frame = readable(&dir, &rels);
        let key = format!(
            "{}/{}/{}",
            frame.rel.scene, frame.rel.camera, frame.rel.date
        );
        stale(&key);
        let n = index.state.read_recover().shards[&key].rows.len() as u64;
        assert_eq!(
            index.indexing(),
            Some(Indexing {
                done: rows - n,
                total: rows
            })
        );
        drop(walking);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        assert!(served(&dir));
    }

    #[test]
    fn a_label_file_of_a_frame_no_line_names_leaves_no_indexing_behind() {
        let dir = Dir::new();
        generate(&dir, 83, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        // A frame on disk that no index line or review line names, labelled.
        let day = dir.join("ir/gate/2026-10-21");
        std::fs::create_dir_all(&day).unwrap();
        let stem = "20261021T555555000Z_stray";
        let mut rec = empty_record();
        rec.id = stem.into();
        std::fs::write(day.join(format!("{stem}.jpg")), b"x").unwrap();
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&rec).unwrap(),
        )
        .unwrap();
        let rel = format!("ir/gate/2026-10-21/{stem}.jpg");
        let frame = Frame::resolve(&dir, &rel).unwrap();
        super::super::super::write(&frame.labels, &LabelFile::default()).unwrap();
        let a = from_index(&dir, &f, None);
        assert_eq!(json(&a), walk(&dir, &f, None));
        assert!(json(&a).get("indexing").is_none());
    }

    // ---- a requested walk of everything (`rescan`) ------------------------------------------

    /// A frame of `rels` whose label file is there and reads, not skipped: an edit of it in place
    /// changes no folder time and the answer.
    fn edited_in_place(dir: &Path, rels: &[String]) -> Frame {
        let frame = rels
            .iter()
            .filter_map(|r| Frame::resolve(dir, r))
            .find(|f| {
                f.record().is_ok()
                    && f.labels()
                        .is_ok_and(|l| l.is_some_and(|l| l.status != Status::Skipped))
            })
            .unwrap();
        let skipped = LabelFile {
            status: Status::Skipped,
            disagreement: Some("edited in place".into()),
            ..LabelFile::default()
        };
        std::fs::write(&frame.labels, serde_json::to_vec(&skipped).unwrap()).unwrap();
        frame
    }

    #[test]
    fn a_rescan_reads_the_in_place_edits_a_scan_misses() {
        let dir = Dir::new();
        // Nothing racy: a scan trusts the folder times, which an edit in place does not move.
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 89, 40, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let index = index_of(&dir).unwrap();
        edited_in_place(&dir, &rels);
        index.pass(Pass::Scan, &|| {});
        assert_ne!(
            json(&from_index(&dir, &f, None)),
            walk(&dir, &f, None),
            "a scan misses an edit in place"
        );
        in_place_edits(&dir, &mut Rng::new(89), &rels);
        let walked = frames_walked(&dir);
        assert!(super::super::rescan(&dir));
        // The thread walks everything now (its minute's scan is far off); the query waits for it.
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        let all = queue::candidates(&dir, QueueSource::All).len() as u64;
        assert!(frames_walked(&dir) - walked >= all, "a walk of everything");
        for f in [recommended_all(), recommended_default(), balance_all()] {
            assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        }
        assert!(
            Arc::ptr_eq(&index, &index_of(&dir).unwrap()),
            "the same index"
        );
    }

    #[test]
    fn a_rescan_shows_as_indexing_from_the_request_to_its_swap() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 97, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        edited_in_place(&dir, &rels);
        let hold = hold(&dir);
        assert!(super::super::rescan(&dir));
        // At once, whether the thread took the request yet or not: the rows are the old ones.
        let first = super::super::answer(&dir, &f, None, None).unwrap();
        assert!(first.indexing.is_some(), "{:?}", first.indexing);
        assert!(hold.reached(), "the walk of everything starts at once");
        let all = queue::candidates(&dir, QueueSource::All).len() as u64;
        let during = super::super::answer(&dir, &f, None, None).unwrap();
        assert_eq!(
            during.indexing,
            Some(Indexing {
                done: 0,
                total: all
            })
        );
        // The old rows serve meanwhile: the edit is not in them yet.
        let mut old = json(&during);
        old.as_object_mut().unwrap().remove("indexing");
        assert_ne!(old, walk(&dir, &f, None));
        drop(hold);
        let after = from_index(&dir, &f, None);
        assert_eq!(json(&after), walk(&dir, &f, None));
        assert!(json(&after).get("indexing").is_none());
    }

    /// Never `done == total` while a requested walk's swap is not in, whatever the counters say.
    #[test]
    fn a_requested_walk_never_says_all_of_them_are_done() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        generate(&dir, 101, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let index = index_of(&dir).unwrap();
        let rows = index.state.read_recover().rows();
        // The thread cannot start a pass while this is held: the states below stay put.
        let walking = index.walk.lock_recover();
        index.full_running.store(true, Ordering::SeqCst);
        index.done.store(rows, Ordering::Release);
        index.total.store(rows, Ordering::Release);
        assert_eq!(
            index.indexing(),
            Some(Indexing {
                done: rows - 1,
                total: rows
            })
        );
        index.full_running.store(false, Ordering::SeqCst);
        assert_eq!(index.indexing(), None);
        // Asked for and not taken yet: none of the rows are known current.
        index.full_due.store(true, Ordering::SeqCst);
        assert_eq!(
            index.indexing(),
            Some(Indexing {
                done: 0,
                total: rows
            })
        );
        index.full_due.store(false, Ordering::SeqCst);
        drop(walking);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
    }

    /// Asked for twice more while a requested walk runs: exactly one more walk, none lost, none
    /// extra.
    #[test]
    fn rescans_during_a_walk_are_one_more_walk() {
        let dir = Dir::new();
        set_clock_ahead(&dir, Duration::from_secs(3600));
        let rels = generate(&dir, 103, 20, false);
        let f = all_any();
        from_index(&dir, &f, None);
        let all = queue::candidates(&dir, QueueSource::All).len() as u64;
        let hold = hold(&dir);
        let before = frames_walked(&dir);
        assert!(super::super::rescan(&dir));
        assert!(hold.reached());
        // An edit while the first walk runs: whichever walk reads it, the last one has it.
        edited_in_place(&dir, &rels);
        assert!(super::super::rescan(&dir));
        assert!(super::super::rescan(&dir));
        drop(hold);
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        assert_eq!(frames_walked(&dir) - before, 2 * all, "two walks");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(frames_walked(&dir) - before, 2 * all, "and no third");
    }

    #[test]
    fn a_rescan_of_a_folder_without_an_index_asks_nothing() {
        let (dir, other) = (Dir::new(), Dir::new());
        generate(&dir, 107, 10, false);
        generate(&other, 109, 10, false);
        assert!(!super::super::rescan(&dir), "no index yet");
        let f = all_any();
        from_index(&dir, &f, None);
        assert!(!super::super::rescan(&other), "another folder's");
        assert!(!super::super::rescan(&dir.join("day")), "a folder in it");
        assert!(
            super::super::rescan(&dir.canonicalize().unwrap()),
            "canonical"
        );
        assert!(super::super::rescan(&dir));
        assert_eq!(json(&from_index(&dir, &f, None)), walk(&dir, &f, None));
        assert!(index_of(&other).is_none(), "none made");
    }
}
