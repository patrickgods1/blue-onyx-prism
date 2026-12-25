//! The walks of the folder under review, one kept answer per folder: the review counts
//! ([`queue::tally`]) and the frames no auto-label run has seen ([`auto_gap`]). A walk runs on its own
//! thread; an ask gets what is kept, however old, and starts the next walk when that is due
//! ([`keep_for`], [`RAIL_GAP`], [`forget_tally`]).

use crate::collect::labels::queue::{self, Tally};
use crate::sync::LockExt;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// One folder's walk, kept.
#[derive(Default)]
pub(super) struct Kept {
    /// When the kept answer was made, how long it took; `None` before the first one.
    pub(super) done: Option<(Instant, Duration, Walked)>,
    /// A walk is running.
    pub(super) walking: bool,
    /// Dropped by a rescan ([`forget_tally`]): what is kept is not fresh, whatever its age, until
    /// a walk that started after the drop is in.
    pub(super) redo: bool,
}

/// The walks, per folder: the review folder, and few others ([`prune_kept`], RA-099).
pub(super) static KEPT: Mutex<BTreeMap<PathBuf, Kept>> = Mutex::new(BTreeMap::new());

/// Folders [`KEPT`] holds at most besides those being walked, as refine's `OPEN_KEEP` and the
/// coverage `KEEP` bound theirs: the review folder and the few the user switched between lately.
pub(super) const KEPT_MAX: usize = 4;

/// Whether [`walked_of`] prunes the process-wide [`KEPT`]. Off in unit tests only: their scratch
/// folders share the one map from parallel threads, and a prune by one test would evict another
/// test's entry between its two asks. The rule itself is tested on a map of its own.
const PRUNE_KEPT: bool = !cfg!(test);

/// Drop from `kept` the entries other than `asked`'s that no walk is filling and whose answer is
/// past its time ([`keep_for`]) or missing (a walk that failed), then, past `max`, the oldest
/// answers among the rest. An entry being walked is never dropped ([`WalkDone`] would find it
/// gone, which it tolerates, but its answer would be lost).
pub(super) fn prune_kept(
    kept: &mut BTreeMap<PathBuf, Kept>,
    asked: &Path,
    now: Instant,
    max: usize,
) {
    kept.retain(|dir, k| {
        dir == asked
            || k.walking
            || k.done
                .as_ref()
                .is_some_and(|(at, took, _)| now.saturating_duration_since(*at) < keep_for(*took))
    });
    while kept.len() > max {
        let oldest = kept
            .iter()
            .filter(|(dir, k)| *dir != asked && !k.walking)
            .min_by_key(|(_, k)| k.done.as_ref().map(|d| d.0))
            .map(|(dir, _)| dir.clone());
        match oldest {
            Some(dir) => drop(kept.remove(&dir)),
            None => break,
        }
    }
}

static WALKED: Condvar = Condvar::new();

/// How long a walk's answer is kept: at least 10 s, and 20 times what it took, so a walk of
/// seconds over a large dataset takes under 5% of a core however often the strip asks.
pub(super) fn keep_for(took: Duration) -> Duration {
    (took * 20).max(Duration::from_secs(10))
}

/// What one walk of a folder found: the [`Tally`] and the [`AutoGap`].
type Walked = (Arc<Tally>, Arc<AutoGap>);

/// Marks a walk over when dropped, panic included, so one failure does not stop the next.
struct WalkDone<'a>(&'a Path, Option<(Tally, AutoGap, Duration)>);

impl Drop for WalkDone<'_> {
    fn drop(&mut self) {
        if let Some(k) = KEPT.lock_recover().get_mut(self.0) {
            k.walking = false;
            if let Some((t, g, took)) = self.1.take() {
                k.done = Some((Instant::now(), took, (Arc::new(t), Arc::new(g))));
            }
        }
        WALKED.notify_all();
    }
}

/// The frames to review that the labelers never looked at, for [`autolabel_gap`]: night and IR
/// ones, and the time in each one's name (to count those that arrived since the last run when the
/// summary is asked, so a run that finishes needs no new walk to be taken into account). Only the
/// labelers' marker counts ([`labelers_looked`]): a run with a model, its marker or its votes, is no
/// labelers run, since the labelers are what finds what the camera's model missed. The queue's own
/// `auto=none` treats any marker or auto evidence as labelled (`collect/labels`, not changed here),
/// so the strip's link names only the scene and the run's own marker check skips the frames the
/// labelers looked at.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct AutoGap {
    pub(crate) night: u64,
    pub(crate) ir: u64,
    /// Seconds since the Unix epoch of each such frame's name stamp
    /// ([`crate::clock::parse_frame_stamp`]), sorted.
    pub(super) arrived: Vec<i64>,
    /// Such frames whose name holds no stamp: counted only when no run has finished.
    pub(super) undated: u64,
}

impl AutoGap {
    /// Such frames named after `t` (seconds since the epoch); every one with None.
    pub(crate) fn newer_than(&self, t: Option<i64>) -> u64 {
        match t {
            None => self.arrived.len() as u64 + self.undated,
            Some(t) => (self.arrived.len() - self.arrived.partition_point(|a| *a <= t)) as u64,
        }
    }
}

/// Whether the labelers looked at a frame whose label file is `f`: its `auto_run` marker is a
/// labelers run's, not a run with a model's.
fn labelers_looked(f: Option<&crate::collect::labels::LabelFile>) -> bool {
    f.and_then(|f| f.auto_run.as_ref()).is_some_and(|r| {
        !r.labeler
            .starts_with(crate::training::autolabel::models::MODEL_MARKER_PREFIX)
    })
}

/// Label files read per piece of [`auto_gap`]'s parallel walk.
const GAP_CHUNK: usize = 512;

/// The [`AutoGap`] of `dir`: the label file of every frame of [`queue::candidates`] (as
/// [`queue::tally`] reads them), on the walk's threads at background priority; the arrival time comes
/// from the frame's name, no file is stat'ed. Frames whose label file does not read are left out,
/// as the tally leaves them out of its counts.
pub(crate) fn auto_gap(dir: &Path) -> AutoGap {
    use crate::collect::labels::queue::QueueSource;
    use crate::collect::labels::{Frame, Status};
    let all = queue::candidates(dir, QueueSource::All);
    let chunks: Vec<&[queue::Candidate]> = all.chunks(GAP_CHUNK).collect();
    let threads = crate::parallel::walk_threads_over(all.len());
    let walker = crate::collect::layout::Walker::new(dir);
    let parts = crate::parallel::map_all_at(
        chunks.len(),
        threads,
        crate::parallel::Spawned::Background,
        &|i| {
            let mut walker = walker.clone();
            let mut g = AutoGap::default();
            for c in chunks.get(i).copied().unwrap_or_default() {
                let Some(frame) = Frame::resolve_in(&mut walker, &c.rel) else {
                    continue;
                };
                let Ok(labels) = frame.labels() else {
                    continue;
                };
                let open = labels
                    .as_ref()
                    .is_none_or(|l| l.status == Status::Unreviewed);
                if !open || labelers_looked(labels.as_ref()) {
                    continue;
                }
                match c.scene.as_str() {
                    "night" => g.night += 1,
                    "ir" => g.ir += 1,
                    _ => {}
                }
                let stem = c.rel.rsplit('/').next().unwrap_or_default();
                match crate::clock::parse_frame_stamp(stem) {
                    Some(t) => g.arrived.push(t.timestamp()),
                    None => g.undated += 1,
                }
            }
            g
        },
    );
    let mut g = AutoGap::default();
    for p in parts {
        g.night += p.night;
        g.ir += p.ir;
        g.undated += p.undated;
        g.arrived.extend(p.arrived);
    }
    g.arrived.sort_unstable();
    g
}

/// The [`Tally`] of `dir`: what is kept, however old, while a new walk runs on its own thread. With
/// nothing kept, waits up to `wait` for the walk (None past that: the page says it is counting and
/// asks again).
pub(in crate::server) fn tally_of(dir: &Path, wait: Duration) -> Option<Arc<Tally>> {
    walked_of(dir, wait).map(|w| w.0)
}

/// [`tally_of`] with the [`AutoGap`] of the same walk.
pub(super) fn walked_of(dir: &Path, wait: Duration) -> Option<Walked> {
    walked_with(dir, wait, Duration::ZERO, spawn_walk)
}

/// The least time between two walks a rail ask starts (`GET /v1/train/summary?rail=1`, every
/// signed-in page off the Train tabs, `assets/shell.js`): an open Home or Stats tab on the
/// machine that runs Blue Iris walks the review folder at most this often. A Train tab asks
/// without it and gets [`keep_for`]'s spacing.
pub(super) const RAIL_GAP: Duration = Duration::from_secs(5 * 60);

/// Starts a walk's thread (the seam [`walked_with`] takes, so a test can make it fail).
pub(super) type SpawnWalk = fn(Box<dyn FnOnce() + Send>) -> std::io::Result<()>;

/// The real [`SpawnWalk`]: a named thread; the OS refusing one is an error, not a panic.
pub(super) fn spawn_walk(walk: Box<dyn FnOnce() + Send>) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("train-tally".into())
        .spawn(walk)
        .map(drop)
}

/// A walk's thread that could not start, logged at most once a minute (the strip polls).
static SPAWN_WARNS: crate::logthrottle::Throttle =
    crate::logthrottle::Throttle::new(Duration::from_secs(60));

/// [`walked_of`] with the thread start passed in. A walk whose thread does not start leaves the
/// folder not walking (QA-092: it stayed "counting" until a restart), so the next ask tries again.
/// An answer younger than `gap` is fresh whatever [`keep_for`] or a rescan says ([`RAIL_GAP`]);
/// such an ask leaves the rescan's mark for the next ask without one.
pub(super) fn walked_with(
    dir: &Path,
    wait: Duration,
    gap: Duration,
    spawn: SpawnWalk,
) -> Option<Walked> {
    let mut kept = KEPT.lock_recover();
    if !kept.contains_key(dir) {
        kept.insert(dir.to_path_buf(), Kept::default());
    }
    if PRUNE_KEPT {
        prune_kept(&mut kept, dir, Instant::now(), KEPT_MAX);
    }
    let k = kept.get_mut(dir)?;
    let fresh = k.done.as_ref().is_some_and(|(at, took, _)| {
        let age = at.elapsed();
        age < gap || (!k.redo && age < keep_for(*took))
    });
    if !fresh && !k.walking {
        k.walking = true;
        // Under the lock and before the walk reads a file: a drop after this redoes it again.
        k.redo = false;
        let owned = dir.to_path_buf();
        let started = spawn(Box::new(move || {
            crate::backend::priority::lower_this_thread(
                crate::backend::priority::ThreadRole::Background,
            );
            let mut done = WalkDone(&owned, None);
            let start = Instant::now();
            let t = queue::tally(&owned);
            let g = auto_gap(&owned);
            done.1 = Some((t, g, start.elapsed()));
        }));
        if let Err(e) = started {
            // Still under the lock: no `WalkDone` will clear it, so clear it here.
            k.walking = false;
            WALKED.notify_all();
            if let Some(held) = SPAWN_WARNS.allow_now() {
                tracing::warn!(
                    similar_since_last_warning = held,
                    "could not start counting the frames of {}: {e}. The system refused a new \
                     thread (too many threads or too little memory); the Train strip says \
                     \"counting\" and tries again on its next refresh.",
                    dir.display()
                );
            }
        }
    }
    let until = Instant::now() + wait;
    loop {
        let k = kept.get(dir)?;
        if let Some((_, _, w)) = &k.done {
            return Some(w.clone());
        }
        let left = until.saturating_duration_since(Instant::now());
        if !k.walking || left.is_zero() {
            return None;
        }
        kept = WALKED
            .wait_timeout(kept, left)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

/// The folder `dir` was rescanned: the next ask walks it again. What is kept still answers
/// meanwhile, as when it is old; a walk running now stores its answer, which is not fresh (it may
/// have read the files before), so the ask after it walks again. No thread is started here.
pub(in crate::server) fn forget_tally(dir: &Path) {
    if let Some(k) = KEPT.lock_recover().get_mut(dir) {
        k.redo = true;
    }
}
